import NotesKit
import Observation
import SwiftUI
import UIKit

/// The session's metrics, kept out of ContentView's state so a reading every second redraws only this tab;
/// redrawing the document each time would inflate the CPU and battery figures being measured.
@Observable
final class LiveMetrics {
    var metrics = Metrics(modelMB: DeviceProbe.modelMB)
}

struct MetricsTab: View {
    let live: LiveMetrics

    var body: some View {
        List {
            Section {
                ForEach(live.metrics.rows, id: \.label) { row in
                    VStack(alignment: .leading, spacing: 2) {
                        Text(row.label)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Text(row.value)
                    }
                }
            } footer: {
                Text("Since launch or New document. iOS has no per-app energy reading, "
                     + "so battery level and the hottest thermal state stand in.")
            }
            Button("Copy for slides") { UIPasteboard.general.string = live.metrics.report }
        }
    }
}
