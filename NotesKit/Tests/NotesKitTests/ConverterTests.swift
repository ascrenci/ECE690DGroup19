import XCTest
@testable import NotesKit

final class ConverterTests: XCTestCase {
    struct Failed: Error {}

    private func convert(_ clause: String, _ output: String) async -> String {
        await Converter.convert(clause) { _ in output }
    }

    func testPlainSpeechNeverReachesTheModel() async {
        let result = await Converter.convert("let's get started") { _ in
            XCTFail("translate called")
            return ""
        }
        XCTAssertEqual(result, "let's get started")
    }

    func testAcceptedOutputLosesTheModelsTrailingPunctuation() async {
        let result = await convert("if f of x equals x cubed", "if $f ( x ) =x^3$ ,")
        XCTAssertEqual(result, "if $f ( x ) =x^3$")
    }

    func testAcceptedOutputIsCleanedUp() async {
        let result = await convert("the domain of f is all reals", "the $\\dom f$ is all reals")
        XCTAssertEqual(result, "the $\\operatorname{dom} f$ is all reals")
    }

    func testRejectedOutputFallsBackToTheClause() async {
        let result = await convert("we'll see why x", "we'll see $\\mathcal { Y }$ x")
        XCTAssertEqual(result, "we'll see why x")
    }

    func testModelErrorFallsBackToTheClause() async {
        let result = await Converter.convert("x plus y") { _ in throw Failed() }
        XCTAssertEqual(result, "x plus y")
    }
}
