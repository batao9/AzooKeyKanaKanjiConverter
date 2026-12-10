#if Zenzai || ZenzaiCPU
import llama
#endif

import Algorithms
import EfficientNGram
import Foundation
import SwiftUtils

enum CandidateEvaluationResult: Sendable, Equatable, Hashable {
    case error
    case pass(score: Float, alternativeConstraints: [AlternativeConstraint])
    case fixRequired(prefixConstraint: [UInt8])
    case wholeResult(String)

    struct AlternativeConstraint: Sendable, Equatable, Hashable {
        var probabilityRatio: Float
        var prefixConstraint: [UInt8]
    }
}

struct ZenzCandidateEvaluator {
    struct TokenAndLogprob: Comparable, Equatable, Sendable {
        static func < (lhs: TokenAndLogprob, rhs: TokenAndLogprob) -> Bool {
            lhs.logprob < rhs.logprob
        }
        var token: llama_token
        var logprob: Float
    }

    struct TopLogitSelection: Equatable, Sendable {
        var maxToken: llama_token
        var maxScore: Float
        var runnerUps: [TokenAndLogprob]
    }

    /// Selects the highest-logit token (and up to 2 runner-ups when `includeRunnerUps` is true)
    /// directly from raw logits without computing full-vocabulary `expf` / `logsumexp`.
    static func selectTopRawLogits(
        logits: UnsafePointer<Float>,
        startIndex: Int,
        count: Int,
        includeRunnerUps: Bool
    ) -> TopLogitSelection? {
        guard count > 0 else {
            return nil
        }
        let endIndex = startIndex + count
        if !includeRunnerUps {
            var maxIndex = -1
            var maxValue = -Float.infinity
            for index in startIndex ..< endIndex {
                let value = logits[index]
                if value.isNaN {
                    continue
                }
                if maxIndex < 0 || value > maxValue {
                    maxValue = value
                    maxIndex = index
                }
            }
            guard maxIndex >= 0 else {
                return nil
            }
            return TopLogitSelection(
                maxToken: llama_token(maxIndex - startIndex),
                maxScore: maxValue,
                runnerUps: []
            )
        }

        var top0Token: llama_token = 0
        var top0Value: Float = -Float.infinity
        var top1Token: llama_token = 0
        var top1Value: Float = -Float.infinity
        var top2Token: llama_token = 0
        var top2Value: Float = -Float.infinity
        var foundCount = 0

        for index in startIndex ..< endIndex {
            let value = logits[index]
            if value.isNaN {
                continue
            }
            if foundCount >= 3 && !(value > top2Value) {
                continue
            }
            let token = llama_token(index - startIndex)
            if foundCount == 0 || value > top0Value {
                top2Token = top1Token
                top2Value = top1Value
                top1Token = top0Token
                top1Value = top0Value
                top0Token = token
                top0Value = value
            } else if foundCount == 1 || value > top1Value {
                top2Token = top1Token
                top2Value = top1Value
                top1Token = token
                top1Value = value
            } else {
                top2Token = token
                top2Value = value
            }
            if foundCount < 3 {
                foundCount += 1
            }
        }

        guard foundCount > 0 else {
            return nil
        }

        var runnerUps: [TokenAndLogprob] = []
        runnerUps.reserveCapacity(2)
        if foundCount >= 2 {
            runnerUps.append(TokenAndLogprob(token: top1Token, logprob: top1Value))
        }
        if foundCount >= 3 {
            runnerUps.append(TokenAndLogprob(token: top2Token, logprob: top2Value))
        }
        return TopLogitSelection(
            maxToken: top0Token,
            maxScore: top0Value,
            runnerUps: runnerUps
        )
    }

    struct EvaluationBatchPlan: Equatable, Sendable {
        var evaluationTokens: [llama_token]
        var startOffset: Int
    }

    /// Builds the minimal token sequence to pass to `llama_decode` for candidate evaluation.
    ///
    /// The evaluation loop inspects `tokens[startOffset + 1 ..< tokens.count]` using logits at
    /// positions `startOffset ..< tokens.count - 1`. The final target token `tokens.last` is
    /// never read for logits and never reused in KV cache on subsequent keystrokes or retries,
    /// so omitting it skips 1 full Transformer token decode and 1 `lm_head` projection with
    /// mathematically identical logits.
    ///
    /// Returns `nil` when `promptTokens` is empty or there are no remaining target tokens
    /// (`startOffset + 1 >= tokens.count`).
    static func makeEvaluationBatchPlan(
        promptTokens: [llama_token],
        candidateTokens: [llama_token],
        addressedTokenCount: Int
    ) -> EvaluationBatchPlan? {
        guard !promptTokens.isEmpty else {
            return nil
        }
        let totalCount = promptTokens.count + candidateTokens.count
        let startOffset = promptTokens.count - 1 + max(0, addressedTokenCount)
        guard startOffset + 1 < totalCount else {
            return nil
        }
        var evaluationTokens: [llama_token] = []
        evaluationTokens.reserveCapacity(totalCount - 1)
        evaluationTokens.append(contentsOf: promptTokens)
        evaluationTokens.append(contentsOf: candidateTokens.dropLast())
        return EvaluationBatchPlan(
            evaluationTokens: evaluationTokens,
            startOffset: startOffset
        )
    }

    static func evaluate(
        context: ZenzContext,
        input: String,
        candidate: Candidate,
        requestRichCandidates: Bool,
        prefixConstraint: Kana2Kanji.PrefixConstraint,
        personalizationMode: (mode: ConvertRequestOptions.ZenzaiMode.PersonalizationMode, base: EfficientNGram, personal: EfficientNGram)?,
        versionDependentConfig: ConvertRequestOptions.ZenzaiVersionDependentMode
    ) -> CandidateEvaluationResult {
        debug("Evaluate", candidate)
        var userDictionaryPrompt = ""
        for item in candidate.data where item.metadata.contains(.isFromUserDictionary) {
            userDictionaryPrompt += "\(item.word)(\(item.ruby.toHiragana()))"
        }
        let prompt = ZenzPromptBuilder.candidateEvaluationPrompt(
            input: input,
            userDictionaryPrompt: userDictionaryPrompt,
            versionDependentConfig: versionDependentConfig
        )
        let normalizedPrompt = context.normalizeForModel(prompt)
        let promptTokens = context.encode(prompt, addBOS: true, addEOS: false)
        defer {
            context.setPreviousEvaluationPromptTokens(promptTokens)
        }
        let prevPrompt = context.previousEvaluationPromptTokens()

        let candidateTokens = context.encode(candidate.text, addBOS: false, addEOS: false)
        let addressedTokens: [llama_token]
        if prevPrompt == promptTokens, !requestRichCandidates {
            var prefix = ""
            for character in candidate.text {
                let newPrefix = prefix + String(character)
                if prefixConstraint.constraint.hasPrefix(newPrefix.utf8) {
                    prefix = newPrefix
                } else {
                    break
                }
            }
            addressedTokens = context.encode(prefix, addBOS: false, addEOS: false)
        } else {
            addressedTokens = []
        }

        let tokens = promptTokens + candidateTokens
        guard let batchPlan = Self.makeEvaluationBatchPlan(
            promptTokens: promptTokens,
            candidateTokens: candidateTokens,
            addressedTokenCount: addressedTokens.count
        ) else {
            return promptTokens.isEmpty ? .error : .pass(score: 0, alternativeConstraints: [])
        }
        let startOffset = batchPlan.startOffset
        guard let logits = context.evaluationLogits(
            tokens: batchPlan.evaluationTokens,
            startOffset: startOffset
        ) else {
            debug("logits unavailable")
            return .error
        }
        let n_vocab = Int(context.vocabSize)
        let hasLearnedData = candidate.data.contains { $0.metadata.contains(.isLearned) }
        let isLearnedToken: [(isLearned: Bool, priority: Float)] = if hasLearnedData {
            Array(repeating: (false, 0), count: promptTokens.count) + candidate.data.flatMap {
                Array(repeating: ($0.metadata.contains(.isLearned), logf(self.learningPriority(data: $0))), count: context.encode($0.word, addBOS: false).count)
            }
        } else {
            []
        }

        var score: Float = 0

        struct AlternativeHighProbToken: Comparable {
            static func < (lhs: AlternativeHighProbToken, rhs: AlternativeHighProbToken) -> Bool {
                lhs.probabilityRatioToMaxProb < rhs.probabilityRatioToMaxProb
            }

            var token: llama_token
            var constraint: [UInt8]
            var probabilityRatioToMaxProb: Float
        }

        let usePersonalization = if let (mode, _, _) = personalizationMode, mode.alpha > 0 { true } else { false }
        var altTokens = FixedSizeHeap<AlternativeHighProbToken>(size: requestRichCandidates ? 5 : 0)
        for (i, tokenID) in tokens.indexed().dropFirst(startOffset + 1) {
            let startIndex = (i - 1 - startOffset) * Int(n_vocab)
            let endIndex = (i - startOffset) * Int(n_vocab)
            let maxToken: llama_token
            let maxScore: Float
            let runnerUps: [TokenAndLogprob]
            let logsumexp: Float

            if usePersonalization, let (mode, baseLM, personalLM) = personalizationMode {
                var sumexp: Float = 0
                for index in startIndex ..< endIndex {
                    sumexp += expf(logits[index])
                }
                logsumexp = logf(sumexp)

                var tokenHeap = FixedSizeHeap<TokenAndLogprob>(size: requestRichCandidates ? 3 : 1)
                let prefix = tokens[..<i].dropFirst(promptTokens.count).map(Int.init)
                let baseProb: [Float]
                let personalProb: [Float]
                if !prefix.isEmpty {
                    baseProb = baseLM.bulkPredict(prefix).map { logf(Float($0) + 1e-7) }
                    personalProb = personalLM.bulkPredict(prefix).map { logf(Float($0) + 1e-7) }
                } else {
                    baseProb = Array(repeating: 0, count: Int(n_vocab))
                    personalProb = baseProb
                }
                for (vocabIndex, (lpb, lpp)) in zip(0 ..< Int(n_vocab), zip(baseProb, personalProb)) {
                    let logp = logits[startIndex + vocabIndex] - logsumexp
                    let personalizedLogp = logp + mode.alpha * (lpp - lpb)
                    tokenHeap.insertIfPossible(TokenAndLogprob(token: llama_token(vocabIndex), logprob: personalizedLogp))
                }
                guard let maxItem = tokenHeap.max else {
                    debug("Max Item could not be found for unknown reason")
                    return .error
                }
                maxToken = maxItem.token
                maxScore = maxItem.logprob
                if requestRichCandidates {
                    tokenHeap.removeMax()
                    runnerUps = tokenHeap.unordered
                } else {
                    runnerUps = []
                }
                score += maxScore
            } else {
                // Without personalization, logsumexp cancels out of argmax, learned-token
                // margin comparisons, and probabilityRatio = exp(logit_j - maxLogit).
                logsumexp = 0
                guard let selection = Self.selectTopRawLogits(
                    logits: logits,
                    startIndex: startIndex,
                    count: n_vocab,
                    includeRunnerUps: requestRichCandidates
                ) else {
                    debug("Max Item could not be found for unknown reason")
                    return .error
                }
                maxToken = selection.maxToken
                maxScore = selection.maxScore
                runnerUps = selection.runnerUps
            }

            if maxToken != tokenID {
                if maxToken == context.eosToken {
                    let cchars: [CChar] = tokens[..<i].reduce(into: []) {
                        $0.append(contentsOf: context.tokenToPiece(token: $1))
                    }
                    let data = Data(cchars.map { UInt8(bitPattern: $0) })
                    let string = String(data: data, encoding: .utf8) ?? ""
                    let wholeResult = String(string.dropFirst(normalizedPrompt.count))
                    return .wholeResult(wholeResult)
                } else {
                    let actualScore = logits[startIndex + Int(tokenID)] - logsumexp
                    let preferLearnedToken = hasLearnedData
                        && i < isLearnedToken.count
                        && isLearnedToken[i].isLearned
                        && actualScore + isLearnedToken[i].priority > maxScore
                    if !preferLearnedToken {
                        let cchars = tokens[..<i].reduce(into: []) {
                            $0.append(contentsOf: context.tokenToPiece(token: $1))
                        } + context.tokenToPiece(token: maxToken)
                        return .fixRequired(prefixConstraint: cchars.dropFirst(normalizedPrompt.utf8.count).map(UInt8.init))
                    }
                }
            } else if !runnerUps.isEmpty {
                let prefix = tokens[..<i].reduce(into: []) {
                    $0.append(contentsOf: context.tokenToPiece(token: $1))
                }.dropFirst(normalizedPrompt.utf8.count)

                for item in runnerUps {
                    altTokens.insertIfPossible(
                        AlternativeHighProbToken(
                            token: item.token,
                            constraint: prefix.map(UInt8.init) + context.tokenToPiece(token: item.token).map(UInt8.init),
                            probabilityRatioToMaxProb: expf(item.logprob - maxScore)
                        )
                    )
                }
            }
        }
        return .pass(
            score: score,
            alternativeConstraints: altTokens.unordered.sorted(by: >).map {
                .init(probabilityRatio: $0.probabilityRatioToMaxProb, prefixConstraint: $0.constraint)
            }
        )
    }

    private static func learningPriority(data: DicdataElement) -> Float {
        // 文字数の長い候補ほど優先的に適用されるようにする
        // 積極的な複合語化の効果を期待
        if 1 <= data.ruby.count && data.ruby.count <= 4 {
            Float(data.ruby.count + 2)
        } else if 5 <= data.ruby.count && data.ruby.count <= 15 {
            Float(data.ruby.count * 2)
        } else {
            30
        }
    }
}
