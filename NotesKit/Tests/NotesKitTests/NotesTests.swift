import XCTest
@testable import NotesKit

final class NotesTests: XCTestCase {
    /// Recorded t5-math-v3 outputs; anything else would be a clause the model must not see.
    private let model = [
        "If f of x equals x cubed": "If $f ( x ) =x^3$ ,",
        "then f prime of x equals three x squared": "then $f ' ( x ) =3x^2$ .",
        "so we get x equals zero": "so we get $x=0$"
    ]

    private func add(_ text: String, _ start: Float, _ end: Float, to notes: inout NoteBuilder) async {
        await notes.add(Segment(text: text, start: start, end: end)) { clause in
            guard let out = self.model[clause] else {
                XCTFail("unexpected T5 input: \(clause)")
                return clause
            }
            return out
        }
    }

    func testFlushedKeepsPendingSegmentsAfterTheLastConfirmedOne() {
        let first = Segment(text: " x squared", start: 0, end: 2)
        let tail = Segment(text: " plus y squared", start: 2, end: 4)
        let blank = Segment(text: " ", start: 4, end: 5)
        let stale = Segment(text: " x squared", start: 0, end: 2)
        XCTAssertEqual(Segment.flushed(confirmed: [first], pending: [stale, tail, blank]), [first, tail])
        XCTAssertEqual(Segment.flushed(confirmed: [], pending: [tail]), [tail])
        XCTAssertEqual(Segment.flushed(confirmed: [first], pending: []), [first])
    }

    func testLectureBecomesParagraphsWithInlineAndDisplayMath() async {
        var notes = NoteBuilder()
        await add(" Um, okay, so let's get started. [BLANK_AUDIO]", 0, 2, to: &notes)
        await add(" If f of x equals x cubed, then f prime of x equals three x squared.", 2.5, 6, to: &notes)
        await add(" Uh, so we get x equals zero.", 6.5, 8, to: &notes)
        await add(" Okay. Any questions?", 11, 12, to: &notes)
        XCTAssertEqual(notes.paragraphs, [
            "so let's get started. If $f ( x ) =x^3$, then\n$$f ' ( x ) =3x^2$$\nso we get\n$$x=0$$",
            "Any questions?"
        ])
        XCTAssertEqual(notes.markdown, notes.paragraphs.joined(separator: "\n\n"))
    }

    func testFillerOnlySegmentAddsNothingButCountsForPauses() async {
        var notes = NoteBuilder()
        await add("Um, uh.", 0, 1, to: &notes)
        XCTAssertEqual(notes.paragraphs, [])
        await add("hello there", 1.5, 2, to: &notes)
        XCTAssertEqual(notes.paragraphs, ["hello there"])
    }

    func testResumedRecordingStartsANewParagraph() async {
        XCTAssertEqual(Segment.resumeOffset(after: []), 0)
        let before = Segment(text: "hello there", start: 0, end: 3)
        let offset = Segment.resumeOffset(after: [before])
        XCTAssertEqual(offset, 3 + NoteBuilder.paragraphPause)
        var notes = NoteBuilder()
        await add(before.text, before.start, before.end, to: &notes)
        await add("good morning", 0 + offset, 1 + offset, to: &notes)
        XCTAssertEqual(notes.paragraphs, ["hello there", "good morning"])
    }

    func testLayout() {
        XCTAssertEqual(NoteBuilder.layout("if $x$", end: ","), "if $x$,")
        XCTAssertEqual(NoteBuilder.layout("$a$ and $b$", end: "."), "$a$ and $b$.")
        XCTAssertEqual(NoteBuilder.layout("so $ x $ .", end: "."), "so \n$$x$$\n .")
    }

    func testFiller() {
        XCTAssertEqual(Filler.strip("Ummm, x, you know, is uh one [Music]"), " x,  is  one ")
        XCTAssertEqual(Filler.stripLeading("Alright, x"), "x")
        XCTAssertEqual(Filler.stripLeading("okayish"), "okayish")
    }
}
