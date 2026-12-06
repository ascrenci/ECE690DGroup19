import XCTest
@testable import NotesKit

/// Real t5-math-v3 outputs from lecture-style probes.
final class MathGuardTests: XCTestCase {
    func testAcceptsFaithfulOutputs() {
        let good = [
            ("if f of x equals x cubed", "if $f ( x ) =x^3$ ,"),
            ("then f prime of x equals three x squared", "then $f ' ( x ) =3x^2$ ."),
            ("remember the gradient of f is the vector of partial derivatives",
             "remember $\\nabla f$ is the vector of partial derivatives"),
            ("now if we set that equal to zero we get x equals zero and y equals zero, which is the minimum",
             "now if we set that equal to zero we get $x=0 , y=0$ , which is the minimum"),
            ("so for f of x y equals x squared plus y squared the gradient is two x comma two y",
             "so for $f ( xy ) =x^2+y^2$ the gradient is two x, two y"),
            ("let me write that down. the integral from zero to one of x d x equals one half.",
             "let me write that down . $\\int_0^1 xdx=1/2$ ."),
            ("x plus y", "$x$ $+y$"),
            ("so a matrix is invertible", "so a matrix is invertible")
        ]
        for (spoken, latex) in good {
            XCTAssertTrue(MathGuard.accepts(spoken: spoken, latex: latex), latex)
        }
    }

    func testRejectsInventedMath() {
        let bad = [
            ("let's get started", "let's get $\\mathcal { C } _ { i } =\\mathcal { C } _ { i } ^ { i }$ ."),
            ("any questions", "any $\\mathcal { Q } _ { i } =\\mathcal { Q } _ { i }$ ,"),
            ("today we're going to talk about eigenvalues",
             "today we're going to talk about $\\mathbf { eigenvalues }$ ."),
            ("we'll see why when we look at the hessian matrix",
             "we'll see $\\mathcal { Y }$ when we look at the hessian matrix"),
            ("okay so today we're going to talk about eigenvalues",
             "$\\mathcal { G } _ { \\text { g } }$ so today we're going to talk about eigenvalues")
        ]
        for (spoken, latex) in bad {
            XCTAssertFalse(MathGuard.accepts(spoken: spoken, latex: latex), latex)
        }
    }

    func testRejectsBrokenLatexAndChangedWords() {
        let bad = [
            ("so this is really important, it will be on the exam",
             "so this is really important , it will be on the exam$ ."),
            ("let me write that down. any questions?", "let me write that down . any questions} }"),
            ("x plus y", "${x$"),
            ("x plus y", "$}x{$"),
            ("x plus y", "$ $"),
            ("so x plus y", "then $x+y$"),
            ("so x plus y now", "so $x+y$ later"),
            ("so x plus y", "so"),
            ("so x", "so x $y$"),
            ("x so y", "$x$ so $y$ so"),
            ("x so y", "$x$ z")
        ]
        for (spoken, latex) in bad {
            XCTAssertFalse(MathGuard.accepts(spoken: spoken, latex: latex), latex)
        }
    }
}
