import XCTest
@testable import NotesKit

final class LaTeXCleanupTests: XCTestCase {
    func testKnownCommandsAndProseStayAsTheyAre() {
        let latex = #"the \dom of $\frac { 1 } { x } \to \infty$ and $\lim_ { x\to 0 } \sin x$"#
        XCTAssertEqual(LaTeXCleanup.clean(latex), latex)
    }

    func testNumberSetsBecomeBlackboardBold() {
        XCTAssertEqual(LaTeXCleanup.clean(#"$x\in\R^n$ and $\NN$"#), #"$x\in\mathbb{R}^n$ and $\mathbb{N}$"#)
    }

    func testCalLettersBecomeCalligraphic() {
        XCTAssertEqual(LaTeXCleanup.clean(#"$\Ccal_1$"#), #"$\mathcal{C}_1$"#)
    }

    func testBoldAndArgOperators() {
        XCTAssertEqual(LaTeXCleanup.clean(#"$\bm { v } = \argmax_x f$"#),
                       #"$\boldsymbol { v } = \operatorname*{arg\,max}_x f$"#)
        XCTAssertEqual(LaTeXCleanup.clean(#"$\argmin_x f$"#), #"$\operatorname*{arg\,min}_x f$"#)
    }

    func testOtherUnknownCommandsBecomeOperatorNames() {
        XCTAssertEqual(LaTeXCleanup.clean(#"$\dom f$ is $\Span ( v ) \cap \RN$"#),
                       #"$\operatorname{dom} f$ is $\operatorname{Span} ( v ) \cap \operatorname{RN}$"#)
        XCTAssertEqual(LaTeXCleanup.clean(#"$\Acalx \xcal$"#), #"$\operatorname{Acalx} \operatorname{xcal}$"#)
    }

    func testLineBreakIsNotACommand() {
        XCTAssertEqual(LaTeXCleanup.clean(#"$a \\x$"#), #"$a \\x$"#)
    }
}
