import XCTest
@testable import NotesKit

final class MathDetectorTests: XCTestCase {
    func testMathWords() {
        for word in ["7", "3x", "seven", "Half", "squared", "integral", "lambda", "x", "F"] {
            XCTAssertTrue(MathDetector.isMathWord(word), word)
        }
        for word in ["a", "I", "matrix", "questions", "let's", ""] {
            XCTAssertFalse(MathDetector.isMathWord(word), word)
        }
    }

    func testClausesFromLectureProbes() {
        for clause in [
            "if f of x equals x cubed",
            "then f prime of x equals three x squared",
            "remember the gradient of f is the vector of partial derivatives",
            "the integral from zero to one of x d x equals one half."
        ] {
            XCTAssertTrue(MathDetector.hasMath(clause), clause)
        }
        for clause in [
            "let's get started",
            "any questions?",
            "so this is really important, it will be on the exam",
            "today we're going to talk about eigenvalues",
            "I think a matrix is nice"
        ] {
            XCTAssertFalse(MathDetector.hasMath(clause), clause)
        }
    }

    func testArticleCountsOnlyNextToAnOperator() {
        XCTAssertTrue(MathDetector.hasMath("so a times b"))
        XCTAssertTrue(MathDetector.hasMath("plus a"))
        XCTAssertFalse(MathDetector.hasMath("a"))
    }

    func testWordsStripPunctuationAndKeepApostrophes() {
        XCTAssertEqual(Words.of("Let's see: f(x), OK?"), ["let's", "see", "f", "x", "ok"])
    }
}
