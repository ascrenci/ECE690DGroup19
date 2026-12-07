import LaTeXSwiftUI
import NotesKit
import SwiftUI

struct ContentView: View {
    @StateObject private var transcriber = Transcriber()
    @State private var translator: T5Translator?
    @State private var translatorError: String?
    @State private var session = Session.idle
    @State private var notes = NoteBuilder()
    @State private var notedCount = 0
    @State private var isNoting = false
    @State private var meter = LiveMetrics()

    var body: some View {
        VStack(spacing: 0) {
            controls
                .padding()
            if let message = transcriber.message ?? translatorError
                ?? (transcriber.isFinishing ? "Transcribing the last words…" : nil) {
                Text(message)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding([.horizontal, .bottom])
            }
            TabView {
                Tab("Live", systemImage: "waveform") { live }
                Tab("Document", systemImage: "doc.text") { document }
                Tab("Metrics", systemImage: "gauge") { MetricsTab(live: meter) }
            }
        }
        .task {
            while !Task.isCancelled {
                meter.metrics.sample(time: ProcessInfo.processInfo.systemUptime, cpuSeconds: DeviceProbe.cpuSeconds(),
                               memoryMB: DeviceProbe.memoryMB(),
                               thermal: ProcessInfo.processInfo.thermalState.rawValue, battery: DeviceProbe.battery())
                try? await Task.sleep(for: .seconds(1))
            }
        }
        .onChange(of: transcriber.whisperSpeed) {
            meter.metrics.whisperSpeed = transcriber.whisperSpeed
        }
        .task {
            await transcriber.loadModel()
            do {
                translator = try await T5Translator()
            } catch {
                translatorError = "LaTeX model failed to load: \(error.localizedDescription)"
            }
        }
        .onChange(of: transcriber.confirmed.count) {
            Task { await noteNewSegments() }
        }
    }

    private var controls: some View {
        HStack {
            ForEach(session.actions, id: \.self) { action in
                Button(action.title) { perform(action) }
                    .buttonStyle(.borderedProminent)
                    .tint(action == .pause ? .red : .accentColor)
                    // A conversion still running would write the old document back after New document clears it.
                    .disabled(!transcriber.isReady || transcriber.isFinishing || (action == .newDocument && isNoting))
            }
            if session == .finished {
                ShareLink(item: notes.markdown)
                    .buttonStyle(.bordered)
            }
        }
    }

    private var live: some View {
        let heard = transcriber.confirmed.map(\.text).joined()
        return ScrollView {
            Group {
                if heard.isEmpty && transcriber.pending.isEmpty {
                    Text("Press Start and speak.")
                        .foregroundStyle(.secondary)
                } else {
                    Text("\(heard)\(Text(transcriber.pending).foregroundStyle(.secondary))")
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding()
            .textSelection(.enabled)
        }
    }

    /// A white page in light mode whatever the system appearance, so it reads like a printed document.
    private var document: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if notes.paragraphs.isEmpty {
                    Text("Your document will appear here.")
                        .foregroundStyle(.secondary)
                }
                ForEach(Array(notes.paragraphs.enumerated()), id: \.offset) { _, paragraph in
                    LaTeX(paragraph)
                        .parsingMode(.onlyEquations)
                        .errorMode(.original)
                }
            }
            .font(.system(.body, design: .serif))
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(24)
            .textSelection(.enabled)
        }
        .background(Color.white)
        .environment(\.colorScheme, .light)
    }

    private func perform(_ action: Session.Action) {
        session = session.after(action)
        switch action {
        case .start, .resume:
            Task { await transcriber.start() }
        case .pause:
            Task { await transcriber.stop() }
        case .finish:
            break
        case .newDocument:
            transcriber.clear()
            notes = NoteBuilder()
            notedCount = 0
            meter.metrics = Metrics(modelMB: DeviceProbe.modelMB)
        }
    }

    /// Converts each confirmed segment once, in order; a single loop so segments never race.
    private func noteNewSegments() async {
        guard !isNoting else { return }
        isNoting = true
        defer { isNoting = false }
        while notedCount < transcriber.confirmed.count {
            let segment = transcriber.confirmed[notedCount]
            notedCount += 1
            var updated = notes
            await updated.add(segment) { text in
                guard let translator else { return text }
                let start = ContinuousClock.now
                defer { meter.metrics.addLatency(ms: (ContinuousClock.now - start).seconds * 1000) }
                return try await translator.translate(text)
            }
            notes = updated
        }
    }
}
