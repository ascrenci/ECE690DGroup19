/// The recording session behind the app's top bar: which buttons it shows and where each press leads.
public enum Session: Equatable, Sendable {
    case idle, recording, paused, finished

    public enum Action: Hashable, Sendable {
        case start, pause, resume, finish, newDocument

        public var title: String {
            switch self {
            case .start: "Start"
            case .pause: "Pause"
            case .resume: "Resume"
            case .finish: "Finish"
            case .newDocument: "New document"
            }
        }
    }

    /// The buttons to show now, in order.
    public var actions: [Action] {
        switch self {
        case .idle: [.start]
        case .recording: [.pause]
        case .paused: [.resume, .finish]
        case .finished: [.newDocument]
        }
    }

    /// The session after `action`; an action not offered right now (a stale double tap) changes nothing.
    public func after(_ action: Action) -> Session {
        guard actions.contains(action) else { return self }
        switch action {
        case .start, .resume: return .recording
        case .pause: return .paused
        case .finish: return .finished
        case .newDocument: return .idle
        }
    }
}
