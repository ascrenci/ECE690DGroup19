import LaTeXSwiftUI
import NotesKit
import SwiftUI

struct ContentView: View {
    @StateObject private var transcriber = Transcriber()
    @State private var translator: T5Translator?
    @State private var notes = NoteBuilder()
    @State private var notedCount = 0
    @State private var isNoting = false
    @State private var notesStatus = "Notes will appear here"

    var body: some View {
        VStack(spacing: 20) {
            Text("Whisper Test")
                .font(.largeTitle)

            Text(transcriber.status)
                .font(.footnote)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)

            ScrollView {
                Text(transcriber.transcript.isEmpty ? "Transcript will appear here" : transcriber.transcript)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
            .frame(maxHeight: 300)
            .padding()
            .background(.quaternary, in: RoundedRectangle(cornerRadius: 12))

            Button(transcriber.isStreaming ? "Stop" : "Start") {
                if !transcriber.isStreaming {
                    notes = NoteBuilder()
                    notedCount = 0
                }
                Task { await transcriber.toggleStreaming() }
            }
            .buttonStyle(.borderedProminent)
            .tint(transcriber.isStreaming ? .red : .accentColor)
            .disabled(transcriber.isBusy)

            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    if notes.paragraphs.isEmpty {
                        Text(notesStatus)
                            .foregroundStyle(.secondary)
                    }
                    ForEach(Array(notes.paragraphs.enumerated()), id: \.offset) { _, paragraph in
                        LaTeX(paragraph)
                            .parsingMode(.onlyEquations)
                            .errorMode(.original)
                    }
                    Text(transcriber.pending)
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .textSelection(.enabled)
            }
            .frame(maxHeight: 300)
            .padding()
            .background(.quaternary, in: RoundedRectangle(cornerRadius: 12))

            ShareLink(item: notes.markdown)
                .disabled(notes.paragraphs.isEmpty)

            // Streaming doesn't expose per-pass timings, so keep the one-shot path for benchmarking.
            Button("Benchmark 5s clip") {
                Task { await transcriber.recordAndTranscribe() }
            }
            .buttonStyle(.bordered)
            .disabled(transcriber.isBusy || transcriber.isStreaming)
        }
        .padding()
        .task {
            await transcriber.loadModel()
            do {
                translator = try await T5Translator()
            } catch {
                notesStatus = "T5 failed, notes will have no LaTeX: \(error.localizedDescription)"
            }
        }
        .onChange(of: transcriber.confirmed.count) {
            Task { await noteNewSegments() }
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
                return try await translator.translate(text)
            }
            notes = updated
        }
    }
}
