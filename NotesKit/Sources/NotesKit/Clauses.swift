import Foundation

/// A piece of speech short enough for the T5, which handles one equation per input and 128 tokens at most.
public struct Clause: Equatable, Sendable {
    public var text: String
    /// The punctuation that ended it in the transcript ("", ",", ".", "?" or "!"), put back after conversion.
    public var end: String

    public init(_ text: String, end: String = "") {
        self.text = text
        self.end = end
    }
}

public enum Clauses {
    /// Well under 128 T5 tokens, which also holds the prompt.
    static let maxWords = 60
    static let relations: Set<String> = ["equals", "equal", "is", "are", "gives"]

    public static func split(_ text: String) -> [Clause] {
        punctuated(text).flatMap { clause in
            let parts = atConnectors(clause.text.split(separator: " ").map(String.init))
            return parts.indices.map {
                Clause(parts[$0].joined(separator: " "), end: $0 == parts.count - 1 ? clause.end : "")
            }
        }
    }

    /// Splits after . , ? ! when followed by a space or the end, so "0.5" and "1,000" stay whole.
    static func punctuated(_ text: String) -> [Clause] {
        var clauses: [Clause] = []
        var current = ""
        let chars = Array(text)
        for (index, char) in chars.enumerated() {
            if ".,?!".contains(char) && (index + 1 == chars.count || chars[index + 1].isWhitespace) {
                clauses.append(Clause(current, end: String(char)))
                current = ""
            } else {
                current.append(char)
            }
        }
        clauses.append(Clause(current))
        return clauses.compactMap { clause in
            let text = clause.text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            return text.isEmpty ? nil : Clause(text, end: clause.end)
        }
    }

    /// Starts a new clause at "then", and at "and" when both sides state a relation ("x equals 1 and y equals 2",
    /// but not "the probability of a and b"); then caps the length.
    static func atConnectors(_ words: [String]) -> [[String]] {
        var parts: [[String]] = [[]]
        for (index, word) in words.enumerated() {
            let lower = word.lowercased()
            let current = parts[parts.count - 1]
            let splitsAnd = lower == "and" && hasRelation(current) && hasRelation(Array(words[(index + 1)...]))
            if !current.isEmpty && (lower == "then" || splitsAnd) {
                parts.append([])
            }
            parts[parts.count - 1].append(word)
        }
        return parts.flatMap { part in
            stride(from: 0, to: part.count, by: maxWords).map { Array(part[$0..<min($0 + maxWords, part.count)]) }
        }
    }

    static func hasRelation(_ words: [String]) -> Bool {
        words.contains { relations.contains($0.lowercased()) }
    }
}
