import Foundation

public enum Converter {
    /// The clause with its spoken math as LaTeX, or the clause unchanged when it has no math, the T5 fails,
    /// or its output doesn't pass `MathGuard`. Accepted output goes through `LaTeXCleanup` so it renders.
    public static func convert(_ clause: String, translate: (String) async throws -> String) async -> String {
        guard MathDetector.hasMath(clause), let latex = try? await translate(clause),
              MathGuard.accepts(spoken: clause, latex: latex) else { return clause }
        // The model ends many outputs with its own " ," or " ."; the transcript's punctuation goes back instead.
        var result = LaTeXCleanup.clean(latex)
        while let last = result.last, " ,.".contains(last) { result.removeLast() }
        return result
    }
}
