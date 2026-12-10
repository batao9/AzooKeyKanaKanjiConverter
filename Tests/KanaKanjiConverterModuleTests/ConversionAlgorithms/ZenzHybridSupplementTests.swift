@testable import KanaKanjiConverterModule
import Foundation
import XCTest

final class ZenzHybridSupplementTests: XCTestCase {
    private func dictionaryURL() -> URL {
        Bundle.module.resourceURL!.standardizedFileURL.appendingPathComponent("DictionaryMock", isDirectory: true)
    }

    private func makeOptions(zenzaiMode: ConvertRequestOptions.ZenzaiMode = .off) -> ConvertRequestOptions {
        let tempDir = FileManager.default.temporaryDirectory
        return ConvertRequestOptions(
            N_best: 10,
            requireJapanesePrediction: .disabled,
            requireEnglishPrediction: .disabled,
            keyboardLanguage: .ja_JP,
            learningType: .nothing,
            memoryDirectoryURL: tempDir,
            sharedContainerURL: tempDir,
            textReplacer: .empty,
            specialCandidateProviders: nil,
            zenzaiMode: zenzaiMode,
            metadata: nil
        )
    }

    func testSelectTopRawLogitsMatchesSoftmaxReference() throws {
        let logits: [Float] = [-12.5, 3.25, -0.4, 7.8, 5.1, 7.2, -3.0, 1.9]
        let maxLogit = logits.max()!
        let sumExp = logits.reduce(Float(0)) { $0 + expf($1 - maxLogit) }
        let logSumExp = maxLogit + logf(sumExp)

        // Single-top mode (requestRichCandidates == false)
        let single = try XCTUnwrap(logits.withUnsafeBufferPointer { buffer in
            ZenzCandidateEvaluator.selectTopRawLogits(
                logits: buffer.baseAddress!,
                startIndex: 0,
                count: buffer.count,
                includeRunnerUps: false
            )
        })
        XCTAssertEqual(single.maxToken, 3)
        XCTAssertEqual(single.maxScore, 7.8)
        XCTAssertTrue(single.runnerUps.isEmpty)

        // Rich mode (requestRichCandidates == true): top-3 tokens and exact probabilityRatio equivalence
        let rich = try XCTUnwrap(logits.withUnsafeBufferPointer { buffer in
            ZenzCandidateEvaluator.selectTopRawLogits(
                logits: buffer.baseAddress!,
                startIndex: 0,
                count: buffer.count,
                includeRunnerUps: true
            )
        })
        XCTAssertEqual(rich.maxToken, 3)
        XCTAssertEqual(rich.maxScore, 7.8)
        XCTAssertEqual(rich.runnerUps.map(\.token), [5, 4])

        for runnerUp in rich.runnerUps {
            let directRatio = expf(runnerUp.logprob - rich.maxScore)
            let softmaxRatio = expf((logits[Int(runnerUp.token)] - logSumExp) - (logits[Int(rich.maxToken)] - logSumExp))
            XCTAssertEqual(directRatio, softmaxRatio, accuracy: 1e-6)
        }

        // Learned-token margin equivalence: (logit - logSumExp) + priority > (maxLogit - logSumExp)
        let priority = logf(6.0)
        let targetIndex = 5
        let rawPrefer = logits[targetIndex] + priority > rich.maxScore
        let softmaxPrefer = (logits[targetIndex] - logSumExp) + priority > (logits[Int(rich.maxToken)] - logSumExp)
        XCTAssertEqual(rawPrefer, softmaxPrefer)
    }

    func testSelectTopRawLogitsHandlesTiesLargeLogitsSmallVocabAndNaN() throws {
        // Empty
        let dummy: [Float] = [1.0]
        XCTAssertNil(dummy.withUnsafeBufferPointer { buffer in
            ZenzCandidateEvaluator.selectTopRawLogits(
                logits: buffer.baseAddress!,
                startIndex: 0,
                count: 0,
                includeRunnerUps: true
            )
        })

        // Count == 1
        let singleElem = try XCTUnwrap(dummy.withUnsafeBufferPointer { buffer in
            ZenzCandidateEvaluator.selectTopRawLogits(
                logits: buffer.baseAddress!,
                startIndex: 0,
                count: 1,
                includeRunnerUps: true
            )
        })
        XCTAssertEqual(singleElem.maxToken, 0)
        XCTAssertTrue(singleElem.runnerUps.isEmpty)

        // Count == 2
        let twoElems: [Float] = [2.0, 5.0]
        let twoResult = try XCTUnwrap(twoElems.withUnsafeBufferPointer { buffer in
            ZenzCandidateEvaluator.selectTopRawLogits(
                logits: buffer.baseAddress!,
                startIndex: 0,
                count: 2,
                includeRunnerUps: true
            )
        })
        XCTAssertEqual(twoResult.maxToken, 1)
        XCTAssertEqual(twoResult.runnerUps.map(\.token), [0])

        // Ties preserve deterministic top-3 selection
        let ties: [Float] = [5.0, 5.0, 5.0, 5.0]
        let tieResult = try XCTUnwrap(ties.withUnsafeBufferPointer { buffer in
            ZenzCandidateEvaluator.selectTopRawLogits(
                logits: buffer.baseAddress!,
                startIndex: 0,
                count: buffer.count,
                includeRunnerUps: true
            )
        })
        XCTAssertEqual(tieResult.maxToken, 0)
        XCTAssertEqual(tieResult.maxScore, 5.0)
        XCTAssertEqual(tieResult.runnerUps.count, 2)
        XCTAssertEqual(expf(tieResult.runnerUps[0].logprob - tieResult.maxScore), 1.0, accuracy: 1e-6)

        // Large positive logits (> 89 where naive expf(logit) overflows to +inf)
        let largeLogits: [Float] = [120.0, 121.5, 121.0, 95.0]
        let largeResult = try XCTUnwrap(largeLogits.withUnsafeBufferPointer { buffer in
            ZenzCandidateEvaluator.selectTopRawLogits(
                logits: buffer.baseAddress!,
                startIndex: 0,
                count: buffer.count,
                includeRunnerUps: true
            )
        })
        XCTAssertEqual(largeResult.maxToken, 1)
        XCTAssertEqual(largeResult.runnerUps.map(\.token), [2, 0])
        XCTAssertEqual(expf(largeResult.runnerUps[0].logprob - largeResult.maxScore), expf(-0.5), accuracy: 1e-6)

        // All -infinity
        let allNegInf: [Float] = [-.infinity, -.infinity, -.infinity]
        let negInfResult = try XCTUnwrap(allNegInf.withUnsafeBufferPointer { buffer in
            ZenzCandidateEvaluator.selectTopRawLogits(
                logits: buffer.baseAddress!,
                startIndex: 0,
                count: buffer.count,
                includeRunnerUps: true
            )
        })
        XCTAssertEqual(negInfResult.maxToken, 0)
        XCTAssertEqual(negInfResult.runnerUps.count, 2)

        // Offset + NaN entries are ignored without corrupting top-3
        let withOffsetAndNaN: [Float] = [999.0, .nan, -5.0, 2.0, .nan, 4.0, 1.0]
        let selection = try XCTUnwrap(withOffsetAndNaN.withUnsafeBufferPointer { buffer in
            ZenzCandidateEvaluator.selectTopRawLogits(
                logits: buffer.baseAddress!,
                startIndex: 1,
                count: 6,
                includeRunnerUps: true
            )
        })
        XCTAssertEqual(selection.maxToken, 4)
        XCTAssertEqual(selection.runnerUps.map(\.token), [2, 5])

        // All NaN returns nil in both modes
        let allNaN: [Float] = [.nan, .nan]
        XCTAssertNil(allNaN.withUnsafeBufferPointer { buffer in
            ZenzCandidateEvaluator.selectTopRawLogits(
                logits: buffer.baseAddress!,
                startIndex: 0,
                count: buffer.count,
                includeRunnerUps: false
            )
        })
        XCTAssertNil(allNaN.withUnsafeBufferPointer { buffer in
            ZenzCandidateEvaluator.selectTopRawLogits(
                logits: buffer.baseAddress!,
                startIndex: 0,
                count: buffer.count,
                includeRunnerUps: true
            )
        })
    }

    func testBuildNormalNBestSupplementReusingMultiNodeLatticeMatchesFreshConverter() {
        let dictURL = self.dictionaryURL()
        let options = self.makeOptions(zenzaiMode: .off)

        for target in ["し", "しし", "ししし"] {
            var inputData = ComposingText()
            inputData.insertAtCursorPosition(target, inputStyle: .direct)

            let freshConverter = KanaKanjiConverter(dictionaryURL: dictURL)
            let expected = freshConverter.requestCandidates(inputData, options: options)

            let hybridConverter = KanaKanjiConverter(dictionaryURL: dictURL)
            let store = DicdataStore(dictionaryURL: dictURL)
            let k2k = Kana2Kanji(dicdataStore: store)
            let state = store.prepareState()
            // Simulate all_zenzai leaving prefix-constrained DP states in a multi-node lattice
            let constrained = k2k.kana2lattice_all_with_prefix_constraint(
                inputData,
                N_best: 3,
                constraint: Kana2Kanji.PrefixConstraint(Array("し".utf8)),
                dicdataStoreState: state
            )

            let supplement = hybridConverter.buildNormalNBestSupplement(
                for: inputData,
                reusing: constrained.lattice,
                options: options,
                needTypoCorrection: false
            )

            XCTAssertFalse(expected.mainResults.isEmpty)
            XCTAssertEqual(supplement.mainResults.map(\.text), expected.mainResults.map(\.text))
            XCTAssertEqual(supplement.firstClauseResults.map(\.text), expected.firstClauseResults.map(\.text))
        }
    }

    func testPartialCommitAndUndoAfterLatticeReuseProducesFreshResults() throws {
        let dictURL = self.dictionaryURL()
        let options = self.makeOptions(zenzaiMode: .off)

        var fullInput = ComposingText()
        fullInput.insertAtCursorPosition("ししし", inputStyle: .direct)
        var suffixInput = ComposingText()
        suffixInput.insertAtCursorPosition("しし", inputStyle: .direct)

        let freshConverter = KanaKanjiConverter(dictionaryURL: dictURL)
        let expectedFull = freshConverter.requestCandidates(fullInput, options: options)

        let converter = KanaKanjiConverter(dictionaryURL: dictURL)
        let initial = converter.requestCandidatesWithNormalNBestSupplement(fullInput, options: options)
        let firstCandidate = try XCTUnwrap(initial.primary.firstClauseResults.first ?? initial.primary.mainResults.first)
        converter.setCompletedData(firstCandidate)

        // Partial commit triggers `kana2lattice_afterComplete`, which mutates `LatticeNode.range` in place.
        let suffixResult = converter.requestCandidates(suffixInput, options: options)
        XCTAssertFalse(suffixResult.mainResults.isEmpty)

        // Restoring the full input (clause undo) must still produce clean results without range corruption.
        let restored = converter.requestCandidatesWithNormalNBestSupplement(fullInput, options: options)
        XCTAssertEqual(restored.primary.mainResults.map(\.text), expectedFull.mainResults.map(\.text))
    }

    func testRequestCandidatesWithNormalNBestSupplementFallbackWithoutModel() {
        let dictURL = self.dictionaryURL()
        var inputData = ComposingText()
        inputData.insertAtCursorPosition("しし", inputStyle: .direct)

        let baselineConverter = KanaKanjiConverter(dictionaryURL: dictURL)
        let expected = baselineConverter.requestCandidates(inputData, options: self.makeOptions(zenzaiMode: .off))

        let hybridOff = KanaKanjiConverter(dictionaryURL: dictURL)
        let offResult = hybridOff.requestCandidatesWithNormalNBestSupplement(
            inputData,
            options: self.makeOptions(zenzaiMode: .off)
        )
        XCTAssertNil(offResult.normalNBestSupplement)
        XCTAssertEqual(offResult.primary.mainResults.map(\.text), expected.mainResults.map(\.text))

        let missingModelURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("nonexistent-zenz-\(UUID().uuidString).gguf")
        let hybridMissingModel = KanaKanjiConverter(dictionaryURL: dictURL)
        let missingResult = hybridMissingModel.requestCandidatesWithNormalNBestSupplement(
            inputData,
            options: self.makeOptions(
                zenzaiMode: .on(
                    weight: missingModelURL,
                    inferenceLimit: 1,
                    requestRichCandidates: true,
                    personalizationMode: nil
                )
            )
        )
        XCTAssertNil(missingResult.normalNBestSupplement)
        XCTAssertEqual(missingResult.primary.mainResults.map(\.text), expected.mainResults.map(\.text))
    }

    func testMakeEvaluationBatchPlanDropsUnusedFinalTokenAndGuardsBoundaries() throws {
        // Multi-token candidate without addressed prefix:
        // prompt=[1, 2, 3], candidate=[10, 20, 30] -> decode [1, 2, 3, 10, 20], logits from pos 2 (3 rows for targets 10, 20, 30).
        let multi = try XCTUnwrap(ZenzCandidateEvaluator.makeEvaluationBatchPlan(
            promptTokens: [1, 2, 3],
            candidateTokens: [10, 20, 30],
            addressedTokenCount: 0
        ))
        XCTAssertEqual(multi.evaluationTokens, [1, 2, 3, 10, 20])
        XCTAssertEqual(multi.startOffset, 2)
        XCTAssertEqual(multi.evaluationTokens.count - multi.startOffset, 3)

        // Single-token candidate:
        // prompt=[1, 2, 3], candidate=[10] -> decode only prompt [1, 2, 3], logits at pos 2 (1 row for target 10).
        let single = try XCTUnwrap(ZenzCandidateEvaluator.makeEvaluationBatchPlan(
            promptTokens: [1, 2, 3],
            candidateTokens: [10],
            addressedTokenCount: 0
        ))
        XCTAssertEqual(single.evaluationTokens, [1, 2, 3])
        XCTAssertEqual(single.startOffset, 2)
        XCTAssertEqual(single.evaluationTokens.count - single.startOffset, 1)

        // With addressed prefix skipping 1 token:
        // prompt=[1, 2, 3], candidate=[10, 20, 30], addressed=1 -> startOffset=3, 2 logit rows (pos 3 & 4 for targets 20 & 30).
        let addressed = try XCTUnwrap(ZenzCandidateEvaluator.makeEvaluationBatchPlan(
            promptTokens: [1, 2, 3],
            candidateTokens: [10, 20, 30],
            addressedTokenCount: 1
        ))
        XCTAssertEqual(addressed.evaluationTokens, [1, 2, 3, 10, 20])
        XCTAssertEqual(addressed.startOffset, 3)
        XCTAssertEqual(addressed.evaluationTokens.count - addressed.startOffset, 2)

        // Boundary guards: empty prompt, empty candidate, addressed == candidate, addressed > candidate (BPE divergence).
        XCTAssertNil(ZenzCandidateEvaluator.makeEvaluationBatchPlan(
            promptTokens: [],
            candidateTokens: [10],
            addressedTokenCount: 0
        ))
        XCTAssertNil(ZenzCandidateEvaluator.makeEvaluationBatchPlan(
            promptTokens: [1, 2, 3],
            candidateTokens: [],
            addressedTokenCount: 0
        ))
        XCTAssertNil(ZenzCandidateEvaluator.makeEvaluationBatchPlan(
            promptTokens: [1, 2, 3],
            candidateTokens: [10, 20],
            addressedTokenCount: 2
        ))
        XCTAssertNil(ZenzCandidateEvaluator.makeEvaluationBatchPlan(
            promptTokens: [1, 2, 3],
            candidateTokens: [10, 20],
            addressedTokenCount: 3
        ))
    }
}
