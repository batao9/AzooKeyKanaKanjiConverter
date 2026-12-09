public struct ConversionResult: Sendable {
    /// 変換候補欄にこのままの順で並べることのできる候補
    public var mainResults: [Candidate]
    /// 入力中の予測変換候補（日本語）
    public var predictionResults: [Candidate] = []
    /// 入力中の英語予測変換候補（`requireEnglishPrediction`由来）
    public var englishPredictionResults: [Candidate] = []
    /// 変換候補のうち最初の文節を変換したもの
    public var firstClauseResults: [Candidate]
}

/// Zenzai 変換結果と同一ラティスを再利用した通常 N-best 補完結果の組
public struct HybridConversionResult: Sendable {
    /// 主変換結果（Zenzai 有効かつモデル利用可能時は Zenzai 候補、それ以外は通常変換候補）。
    /// `normalNBestSupplement` が非 `nil` の場合、`primary.mainResults` は重複回避のため
    /// `wordCandidates`（辞書単単語・付加候補・特殊候補）を省略します。
    public var primary: ConversionResult
    /// Zenzai 実行時に同一ラティスから生成した通常 N-best 補完結果（`wordCandidates` を含む。Zenzai 未実行時は `nil`）。
    public var normalNBestSupplement: ConversionResult?

    public init(primary: ConversionResult, normalNBestSupplement: ConversionResult? = nil) {
        self.primary = primary
        self.normalNBestSupplement = normalNBestSupplement
    }
}
