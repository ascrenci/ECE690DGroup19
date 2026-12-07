import Foundation

/// One confirmed Whisper segment; times in seconds from the start of the recording.
public struct Segment: Equatable, Sendable {
    public var text: String
    public var start: Float
    public var end: Float

    public init(text: String, start: Float, end: Float) {
        self.text = text
        self.start = start
        self.end = end
    }

    /// The segments to keep once streaming stops. Whisper holds back its newest segments until more speech
    /// confirms them; after the last word nothing will, so they are final too. Skips blank ones and any that
    /// overlap what is already confirmed.
    /// Where a resumed recording's times start: each recording counts from zero, so shifting it a paragraph
    /// pause past the last segment keeps times increasing and starts the resumed speech on a new paragraph.
    public static func resumeOffset(after confirmed: [Segment]) -> Float {
        confirmed.last.map { $0.end + NoteBuilder.paragraphPause } ?? 0
    }

    public static func flushed(confirmed: [Segment], pending: [Segment]) -> [Segment] {
        let after = confirmed.last?.end ?? -.infinity
        return confirmed + pending.filter { $0.end > after && !$0.text.allSatisfy(\.isWhitespace) }
    }
}

/// Builds Markdown notes with `$math$` from segments as Whisper confirms them, converting each segment once.
public struct NoteBuilder: Sendable {
    static let paragraphPause: Float = 2
    /// Prose that may sit next to an equation that still gets its own line ("so $x=0$").
    static let connectors: Set<String> = ["so", "then", "and", "we", "get", "which", "is", "thus", "therefore"]

    /// Untidied, so a paragraph that ends in a displayed equation keeps the line break after it.
    private var raw: [String] = []
    private var lastEnd: Float?

    public init() {}

    public var paragraphs: [String] { raw.map(Self.tidy) }
    public var markdown: String { paragraphs.joined(separator: "\n\n") }

    public mutating func add(_ segment: Segment, translate: (String) async throws -> String) async {
        defer { lastEnd = segment.end }
        var parts: [String] = []
        for clause in Clauses.split(Filler.strip(segment.text)) {
            let text = Filler.stripLeading(clause.text)
            if text.isEmpty { continue }
            parts.append(Self.layout(await Converter.convert(text, translate: translate), end: clause.end))
        }
        if parts.isEmpty { return }
        let text = parts.joined(separator: " ")
        if let lastEnd, segment.start - lastEnd < Self.paragraphPause, let last = raw.popLast() {
            raw.append(last + " " + text)
        } else {
            raw.append(text)
        }
    }

    /// A clause that is one equation plus connectors becomes a displayed equation on its own line.
    static func layout(_ converted: String, end: String) -> String {
        let pieces = converted.components(separatedBy: "$")
        guard pieces.count == 3, Words.of(pieces[0] + " " + pieces[2]).allSatisfy(connectors.contains) else {
            return converted + end
        }
        return "\(pieces[0])\n$$\(pieces[1].trimmingCharacters(in: .whitespaces))$$\n\(pieces[2])"
    }

    /// Single spaces, no blank lines or spaces around line breaks.
    static func tidy(_ text: String) -> String {
        text.components(separatedBy: "\n")
            .map { $0.split(separator: " ").joined(separator: " ") }
            .filter { !$0.isEmpty }
            .joined(separator: "\n")
    }
}

enum Filler {
    /// Drops hesitations and Whisper's bracketed tags ("[BLANK_AUDIO]").
    static func strip(_ text: String) -> String {
        text.replacing(#/\[[^\]]*\]|\b(um+|uh+|erm|you know)\b,?/#.ignoresCase(), with: "")
    }

    /// Drops a clause-opening "okay"/"alright", which only fills a pause there.
    static func stripLeading(_ text: String) -> String {
        text.replacing(#/^(okay|ok|alright)\b,?\s*/#.ignoresCase(), with: "").trimmingCharacters(in: .whitespaces)
    }
}
