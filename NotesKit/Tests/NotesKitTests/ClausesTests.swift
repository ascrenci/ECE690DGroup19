import XCTest
@testable import NotesKit

final class ClausesTests: XCTestCase {
    func testSplitsAtPunctuationAndKeepsIt() {
        XCTAssertEqual(Clauses.split(" let me write that down.  The integral is 0.5, right?  Yes! and 1,000 more"), [
            Clause("let me write that down", end: "."),
            Clause("The integral is 0.5", end: ","),
            Clause("right", end: "?"),
            Clause("Yes", end: "!"),
            Clause("and 1,000 more")
        ])
    }

    func testSplitsBetweenEquations() {
        XCTAssertEqual(
            Clauses.split(
                "if f of x equals x cubed then f prime of x equals three x squared and f double prime is six x."
            ).map(\.text),
            ["if f of x equals x cubed", "then f prime of x equals three x squared", "and f double prime is six x"]
        )
        XCTAssertEqual(Clauses.split("then x is one.").map(\.text), ["then x is one"])
    }

    func testKeepsAndInsideOneEquation() {
        let text = "the probability of a given b equals the probability of a and b over the probability of b"
        XCTAssertEqual(Clauses.split(text).map(\.text), [text])
        XCTAssertEqual(Clauses.split("x and y").map(\.text), ["x and y"])
    }

    func testCapsLongClauses() {
        let words = (1...130).map { "w\($0)" }
        let clauses = Clauses.split(words.joined(separator: " ") + ".")
        XCTAssertEqual(clauses.map { $0.text.split(separator: " ").count }, [60, 60, 10])
        XCTAssertEqual(clauses.map(\.end), ["", "", "."])
    }

    func testEmptyText() {
        XCTAssertEqual(Clauses.split("  . "), [])
    }
}
