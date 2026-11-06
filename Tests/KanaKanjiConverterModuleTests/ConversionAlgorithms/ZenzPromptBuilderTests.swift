@testable import KanaKanjiConverterModule
import XCTest

final class ZenzPromptBuilderTests: XCTestCase {
    func testRightContextPromptsOmitEmptyTagsAndPreserveUnicodeBoundaries() {
        let modes: [(ConvertRequestOptions.ZenzaiV3DependentMode, String)] = [
            (.init(), ""),
            (.init(leftSideContext: "", rightSideContext: ""), ""),
            (.init(rightSideContext: "を渡る"), "\u{EE07}を渡る"),
            (.init(leftSideContext: "川の", rightSideContext: "を渡る"), "\u{EE02}川の\u{EE07}を渡る"),
            (.init(leftSideContext: "前😀か\u{3099}", maxLeftSideContextLength: 2,
                   rightSideContext: "👨‍👩‍👧‍👦か\u{3099}\n後", maxRightSideContextLength: 2),
             "\u{EE02}😀か\u{3099}\u{EE07}👨‍👩‍👧‍👦か\u{3099}"),
            (.init(rightSideContext: "後", maxRightSideContextLength: 0), ""),
            (.init(rightSideContext: "後", maxRightSideContextLength: -1), ""),
            (.init(rightSideContext: String(repeating: "右", count: 41)), "\u{EE07}" + String(repeating: "右", count: 40))
        ]
        for (mode, prefix) in modes {
            XCTAssertEqual(ZenzPromptBuilder.candidateEvaluationPrompt(input: "ハシ", userDictionaryPrompt: "",
                versionDependentConfig: .v3(mode)), prefix + "\u{EE00}ハシ\u{EE01}")
            XCTAssertEqual(ZenzPromptBuilder.inputPredictionPrompt(leftSideContext: mode.leftSideContext ?? "",
                composingText: "はし", versionDependentConfig: .v3(mode)), prefix + "\u{EE00}ハシ")
        }
        XCTAssertNotEqual(ConvertRequestOptions.ZenzaiV3DependentMode(rightSideContext: "を渡る"),
                          ConvertRequestOptions.ZenzaiV3DependentMode(rightSideContext: "を使う"))
    }

    func testTypoCorrectionPromptPrefixWithoutLeftContextUsesOnlyInputTag() {
        let prompt = ZenzPromptBuilder.typoCorrectionPromptPrefix(leftSideContext: "")
        XCTAssertEqual(prompt, "\u{EE00}")
    }

    func testInputPredictionPromptV3BuildsPromptWithConditionsAndTrimmedContext() {
        let mode = ConvertRequestOptions.ZenzaiV3DependentMode(
            profile: "profile",
            topic: "topic",
            style: "style",
            preference: "preference",
            leftSideContext: nil,
            maxLeftSideContextLength: 2
        )
        let prompt = ZenzPromptBuilder.inputPredictionPrompt(
            leftSideContext: "abcdef",
            composingText: "かんじ",
            versionDependentConfig: .v3(mode)
        )

        XCTAssertEqual(
            prompt,
            "\u{EE03}profile\u{EE04}topic\u{EE05}style\u{EE06}preference\u{EE02}ef\u{EE00}カンジ"
        )
    }

    func testCandidateEvaluationPromptV2BuildsPromptWithDictionaryAndProfile() {
        let mode = ConvertRequestOptions.ZenzaiV2DependentMode(
            profile: "profile",
            leftSideContext: "abcdef",
            maxLeftSideContextLength: 3
        )
        let prompt = ZenzPromptBuilder.candidateEvaluationPrompt(
            input: "ヘンカン",
            userDictionaryPrompt: "単語(たんご)",
            versionDependentConfig: .v2(mode)
        )

        XCTAssertEqual(
            prompt,
            "\u{EE00}ヘンカン\u{EE02}辞書:単語(たんご)・プロフィール:profile・発言:def\u{EE01}"
        )
    }
}
