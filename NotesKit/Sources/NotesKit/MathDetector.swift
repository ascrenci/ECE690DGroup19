import Foundation

/// Decides whether spoken text contains math, so the T5 only sees clauses it was trained on:
/// every training row has an equation, so on plain speech it invents one.
public enum MathDetector {
    static let numbers: Set<String> = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
        "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand",
        "half", "halves", "third", "thirds", "quarter", "quarters"
    ]

    static let operators: Set<String> = [
        "plus", "minus", "times", "over", "divided", "equals", "squared", "cubed", "power", "root", "sqrt",
        "prime", "integral", "sum", "product", "limit", "derivative", "log", "ln", "sine", "sin", "cosine",
        "cos", "tangent", "tan", "factorial", "infinity", "pi", "greater", "less"
    ]

    static let greek: Set<String> = [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu",
        "nu", "xi", "omicron", "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega"
    ]

    /// "a" and "i" are usually ordinary words, so they only count next to an operator ("a times x").
    static let ambiguousLetters: Set<String> = ["a", "i"]

    public static func isMathWord(_ word: String) -> Bool {
        let word = word.lowercased()
        if word.first?.isNumber == true || numbers.contains(word) || operators.contains(word) || greek.contains(word) {
            return true
        }
        return word.count == 1 && word.first?.isLetter == true && !ambiguousLetters.contains(word)
    }

    public static func hasMath(_ clause: String) -> Bool {
        let words = Words.of(clause)
        for (index, word) in words.enumerated() {
            if isMathWord(word) { return true }
            if ambiguousLetters.contains(word) {
                let neighbours = [index - 1, index + 1].filter(words.indices.contains).map { words[$0] }
                if neighbours.contains(where: operators.contains) { return true }
            }
        }
        return false
    }
}

enum Words {
    /// Lowercased words with punctuation stripped (apostrophes kept, so "let's" stays one word).
    static func of(_ text: String) -> [String] {
        text.lowercased()
            .split(whereSeparator: { !($0.isLetter || $0.isNumber || $0 == "'") })
            .map(String.init)
    }
}
