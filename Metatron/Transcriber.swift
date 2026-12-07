import Combine
import Foundation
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
    /// True while the final pass after a stop transcribes the last words; the document isn't complete yet.
    @Published private(set) var isFinishing = false
    /// Seconds of audio per second of work in the last final pass; the stream's own passes don't report timings.
    @Published private(set) var whisperSpeed: Double?
    /// Loading progress or the last failure; nil when there is nothing to report.
    @Published private(set) var message: String?

    private var whisper: WhisperKit?
    private var streamer: AudioStreamTranscriber?
    private var pendingSegments: [NotesKit.Segment] = []
    /// Where the current recording's confirmed speech ends, in its own seconds.
    private var confirmedEnd: Float = 0

    // Strip <|startoftranscript|>/<|0.00|> from text; keep timestamps, streaming uses them to confirm segments.
    private let decodingOptions = DecodingOptions(skipSpecialTokens: true)

    // tiny.en / base.en are safe for a free-signed sideloaded app; larger models may exceed memory limits.
    private let modelName = "base.en"

    func loadModel() async {
        guard whisper == nil else { return }
        message = "Loading \(modelName)… (first launch downloads + compiles, can take a minute)"
        do {
            whisper = try await Self.loadWhisper(modelName)
            isReady = true
            message = nil
        } catch {
            message = "Speech model failed to load: \(error.localizedDescription)"
        }
    }

    private static let savedFolderKey = "whisperModelFolder"

    /// WhisperKit contacts Hugging Face on every load unless handed a local folder, so launches after the first
    /// reuse the first download and work offline. The folder is saved relative to the app's home directory,
    /// whose absolute path changes when the app is reinstalled.
    private static func loadWhisper(_ model: String) async throws -> WhisperKit {
        let home = URL(fileURLWithPath: NSHomeDirectory()).resolvingSymlinksInPath().path
        if let relative = UserDefaults.standard.string(forKey: savedFolderKey) {
            let folder = home + "/" + relative
            // load: true, else WhisperKit defers loading (and the tokenizer streaming needs) to the first transcribe().
            if FileManager.default.fileExists(atPath: folder), let whisper = try? await WhisperKit(
                WhisperKitConfig(model: model, modelFolder: folder, load: true, download: false)
            ) {
                return whisper
            }
        }
        let whisper = try await WhisperKit(WhisperKitConfig(model: model, load: true))
        if let folder = whisper.modelFolder?.resolvingSymlinksInPath().path, folder.hasPrefix(home + "/") {
            UserDefaults.standard.set(String(folder.dropFirst(home.count + 1)), forKey: savedFolderKey)
        }
        return whisper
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
            decodingOptions: decodingOptions
        ) { [weak self] _, state in
            let shift = { (segment: TranscriptionSegment) in
                NotesKit.Segment(text: segment.text, start: segment.start + offset, end: segment.end + offset)
            }
            // Confirmed segments are final; the rest is the model's current guess and may still change.
            let confirmed = base + state.confirmedSegments.map(shift)
            let unconfirmed = state.unconfirmedSegments.map(shift)
            let confirmedEnd = state.lastConfirmedSegmentEndSeconds
            Task { @MainActor in
                // An update queued before stop must not undo the final flush below.
                guard let self, self.streamer != nil else { return }
                self.confirmed = confirmed
                self.confirmedEnd = confirmedEnd
                self.pendingSegments = unconfirmed
                self.pending = unconfirmed.map(\.text).joined()
            }
        }
        self.streamer = streamer
        confirmedEnd = 0
        message = nil
        do {
            // Returns only after stop() ends the loop.
            try await streamer.startStreamTranscription()
        } catch {
            message = "Recording failed: \(error.localizedDescription)"
        }
        isFinishing = true
        let tail = await finalPass(whisper, offset: offset) ?? pendingSegments
        confirmed = NotesKit.Segment.flushed(confirmed: confirmed, pending: tail)
        pendingSegments = []
        pending = ""
        isFinishing = false
        self.streamer = nil
    }

    /// Streaming only transcribes once a second of new audio has built up and stops without a last pass, so
    /// the words just before a stop were never heard. Transcribes everything after the confirmed speech once
    /// more, the way the stream's own passes do; nil if that fails, so the caller keeps the stream's last guess.
    private func finalPass(_ whisper: WhisperKit, offset: Float) async -> [NotesKit.Segment]? {
        var options = decodingOptions
        options.clipTimestamps = [confirmedEnd]
        // Stopping keeps the recorded samples; only the next recording clears them.
        let samples = Array(whisper.audioProcessor.audioSamples)
        let start = ContinuousClock.now
        guard let results = try? await whisper.transcribe(audioArray: samples, decodeOptions: options) else {
            return nil
        }
        let audioSeconds = Double(samples.count) / Double(WhisperKit.sampleRate) - Double(confirmedEnd)
        // Under half a second of new audio gives a noisy speed.
        if audioSeconds > 0.5 { whisperSpeed = audioSeconds / (ContinuousClock.now - start).seconds }
        return results.flatMap(\.segments).map {
            NotesKit.Segment(text: $0.text, start: $0.start + offset, end: $0.end + offset)
        }
    }

    func stop() async {
        await streamer?.stopStreamTranscription()
    }

    /// Forgets the document, for a new one.
    func clear() {
        confirmed = []
        pendingSegments = []
        pending = ""
        whisperSpeed = nil
    }
}
