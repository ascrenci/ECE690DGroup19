import XCTest
@testable import NotesKit

final class SessionTests: XCTestCase {
    func testStartPauseResumeFinishNewDocument() {
        var session = Session.idle
        XCTAssertEqual(session.actions, [.start])
        session = session.after(.start)
        XCTAssertEqual(session, .recording)
        XCTAssertEqual(session.actions, [.pause])
        session = session.after(.pause)
        XCTAssertEqual(session.actions, [.resume, .finish])
        XCTAssertEqual(session.after(.resume), .recording)
        session = session.after(.finish)
        XCTAssertEqual(session.actions, [.newDocument])
        XCTAssertEqual(session.after(.newDocument), .idle)
    }

    func testActionsNotOfferedChangeNothing() {
        XCTAssertEqual(Session.idle.after(.pause), .idle)
        XCTAssertEqual(Session.recording.after(.finish), .recording)
        XCTAssertEqual(Session.finished.after(.resume), .finished)
    }

    func testTitles() {
        XCTAssertEqual([Session.Action.start, .pause, .resume, .finish, .newDocument].map(\.title),
                       ["Start", "Pause", "Resume", "Finish", "New document"])
    }
}
