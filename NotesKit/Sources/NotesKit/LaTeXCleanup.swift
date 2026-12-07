/// Rewrites commands the renderer doesn't know (the model copies them from paper preambles: `\R`, `\dom`,
/// `\argmax`) into ones it does, since a single unknown command shows the whole equation as source.
public enum LaTeXCleanup {
    public static func clean(_ latex: String) -> String {
        latex.split(separator: "$", omittingEmptySubsequences: false).enumerated().map { index, part -> String in
            guard !index.isMultiple(of: 2) else { return String(part) }
            // `\\` is a line break, not the start of a command.
            return String(part.replacing(#/\\(?:\\|([A-Za-z]+))/#) { match in
                match.1.map { rewrite(String($0)) } ?? #"\\"#
            })
        }.joined(separator: "$")
    }

    static func rewrite(_ name: String) -> String {
        if known.contains(name) { return "\\" + name }
        if let letter = name.first, "RNQZC".contains(letter), name.allSatisfy({ $0 == letter }) {
            return "\\mathbb{\(letter)}"
        }
        if name.count == 4, name.hasSuffix("cal"), let letter = name.first, letter.isUppercase {
            return "\\mathcal{\(letter)}"
        }
        switch name {
        case "bm": return "\\boldsymbol"
        case "argmax", "argmin": return "\\operatorname*{arg\\,\(name.dropFirst(3))}"
        default: return "\\operatorname{\(name)}"
        }
    }
}
