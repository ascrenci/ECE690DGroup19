import Combine
import NotesKit
import WhisperKit

/// Live Whisper transcription for one document, across any number of pause/resume recordings.
@MainActor
final class Transcriber: ObservableObject {
    /// Final segments of the whole document, in order, with times counted across recordings; Whisper never
    /// revises them, so notes can be built from each one once.
    @Published private(set) var confirmed: [NotesKit.Segment] = []
    /// The model's current guess after the confirmed segments; may still change.
    @Published private(set) var pending = ""
    @Published private(set) var isReady = false
    /// Loading progress or the last failure; nil when there is nothing to report.
    @Published private(set) var message: String?

    private var whisper: WhisperKit?
    private var streamer: AudioStreamTranscriber?
    private var pendingSegments: [NotesKit.Segment] = []

    // tiny.en / base.en are safe for a free-signed sideloaded app; larger models may exceed memory limits.
    private let modelName = "base.en"

    func loadModel() async {
        guard whisper == nil else { return }
        message = "Loading \(modelName)… (first launch downloads + compiles, can take a minute)"
        do {
            // load: true, else WhisperKit defers loading (and the tokenizer streaming needs) to the first transcribe().
            whisper = try await WhisperKit(WhisperKitConfig(model: modelName, load: true))
            isReady = true
            message = nil
        } catch {
            message = "Speech model failed to load: \(error.localizedDescription)"
        }
    }

    /// Records until `stop()`, appending to the document.
    func start() async {
        guard streamer == nil, let whisper, let tokenizer = whisper.tokenizer else { return }
        let base = confirmed
        let offset = NotesKit.Segment.resumeOffset(after: base)

        let streamer = AudioStreamTranscriber(
            audioEncoder: whisper.audioEncoder,
            featureExtractor: whisper.featureExtractor,
            segmentSeeker: whisper.segmentSeeker,
            textDecoder: whisper.textDecoder,
            tokenizer: tokenizer,
            audioProcessor: whisper.audioProcessor,
            // Strip <|startoftranscript|>/<|0.00|> from text; keep timestamps, streaming uses them to confirm segments.
            decodingOptions: DecodingOptions(skipSpecialTokens: true)
        ) { [weak self] _, state in
            let shift = { (segment: TranscriptionSegment) in
                NotesKit.Segment(text: segment.text, start: segment.start + offset, end: segment.end + offset)
            }
            // Confirmed segments are final; the rest is the model's current guess and may still change.
            let confirmed = base + state.confirmedSegments.map(shift)
            let unconfirmed = state.unconfirmedSegments.map(shift)
            Task { @MainActor in
                // An update queued before stop must not undo the final flush below.
                guard let self, self.streamer != nil else { return }
                self.confirmed = confirmed
                self.pendingSegments = unconfirmed
                self.pending = unconfirmed.map(\.text).joined()
            }
        }
        self.streamer = streamer
        message = nil
        do {
            // Returns only after stop() ends the loop.
            try await streamer.startStreamTranscription()
        } catch {
            message = "Recording failed: \(error.localizedDescription)"
        }
        self.streamer = nil
        confirmed = NotesKit.Segment.flushed(confirmed: confirmed, pending: pendingSegments)
        pendingSegments = []
        pending = ""
    }

    func stop() async {
        await streamer?.stopStreamTranscription()
    }

    /// Forgets the document, for a new one.
    func clear() {
        confirmed = []
        pendingSegments = []
        pending = ""
    }
}
