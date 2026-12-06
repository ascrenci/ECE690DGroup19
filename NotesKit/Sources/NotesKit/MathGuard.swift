import Foundation

/// Accepts a T5 output only if it can be traced back to its input: the prose around the math is the input's
/// own words in order, and each `$...$` replaced a stretch of input that contains math words.
/// Catches invented math ("any questions" -> "any $\mathcal{Q}$") and broken LaTeX; it cannot judge whether
/// the math itself is right.
public enum MathGuard {
    public static func accepts(spoken: String, latex: String) -> Bool {
        let pieces = latex.components(separatedBy: "$")
        guard pieces.count % 2 == 1 else { return false }
        let proses = stride(from: 0, to: pieces.count, by: 2).map { pieces[$0] }
        let maths = stride(from: 1, to: pieces.count, by: 2).map { pieces[$0] }
        guard maths.allSatisfy(isWellFormed), !proses.contains(where: { $0.contains(where: "\\{}^_".contains) }) else {
            return false
        }

        // The model writes a spoken "comma" as ",", which Words drops, so the input loses it too.
        let input = Words.of(spoken).filter { $0 != "comma" }
        var pos = 0
        var mathStart: Int?
        for (index, prose) in proses.enumerated() {
            if index > 0 && mathStart == nil { mathStart = pos }
            let words = Words.of(prose)
            if words.isEmpty { continue }  // adjacent math spans, or trailing punctuation
            if let start = mathStart {
                guard let found = find(words, in: input, from: start + 1),
                      MathDetector.hasMath(input[start..<found].joined(separator: " ")) else { return false }
                pos = found + words.count
                mathStart = nil
            } else {
                guard input.dropFirst(pos).starts(with: words) else { return false }
                pos += words.count
            }
        }
        if let start = mathStart {
            return MathDetector.hasMath(input.dropFirst(start).joined(separator: " "))
        }
        return pos == input.count
    }

    static func isWellFormed(_ math: String) -> Bool {
        var depth = 0
        for char in math {
            if char == "{" { depth += 1 }
            if char == "}" { depth -= 1 }
            if depth < 0 { return false }
        }
        return depth == 0 && !math.allSatisfy(\.isWhitespace)
    }

    static func find(_ words: [String], in input: [String], from start: Int) -> Int? {
        guard start + words.count <= input.count else { return nil }
        return (start...(input.count - words.count)).first { input[$0..<($0 + words.count)].elementsEqual(words) }
    }
}
