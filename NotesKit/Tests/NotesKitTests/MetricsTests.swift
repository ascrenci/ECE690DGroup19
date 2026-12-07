import XCTest
@testable import NotesKit

final class MetricsTests: XCTestCase {
    func testEmptyMetricsReportNothingYet() {
        let metrics = Metrics()
        XCTAssertNil(metrics.meanMS)
        XCTAssertNil(metrics.medianMS)
        XCTAssertNil(metrics.p95MS)
        XCTAssertEqual(metrics.report, """
            T5 latency: no math phrases yet
            Whisper: after the first pause
            Memory: 0 MB now, 0 MB peak
            CPU: 0% of one core
            Battery: unavailable
            Thermal: worst: nominal
            Model: unknown
            """)
    }

    func testLatencyStatsUseNearestRank() {
        var metrics = Metrics()
        for value in 1...20 { metrics.addLatency(ms: Double(value) * 10) }
        XCTAssertEqual(metrics.meanMS, 105)
        XCTAssertEqual(metrics.medianMS, 100)
        XCTAssertEqual(metrics.p95MS, 190)
        XCTAssertEqual(metrics.rows[0].value, "20 phrases: mean 105 ms, median 100 ms, p95 190 ms")
    }

    func testSamplesTrackCPUPeakMemoryHeatAndBattery() {
        var metrics = Metrics(modelMB: 47.34)
        metrics.whisperSpeed = 3.26
        metrics.sample(time: 100, cpuSeconds: 5, memoryMB: 180, thermal: 1, battery: 0.9)
        XCTAssertEqual(metrics.cpuPercent, 0)
        metrics.sample(time: 102, cpuSeconds: 6.5, memoryMB: 240, thermal: 0, battery: 0.9)
        XCTAssertEqual(metrics.cpuPercent, 75, accuracy: 1e-9)
        metrics.sample(time: 222, cpuSeconds: 66.5, memoryMB: 200, thermal: 0, battery: 0.88)
        // A reading at the same instant can't give a rate, so the last one stands.
        metrics.sample(time: 222, cpuSeconds: 70, memoryMB: 200, thermal: 0, battery: 0.88)
        XCTAssertEqual(metrics.cpuPercent, 50, accuracy: 1e-9)
        XCTAssertEqual(metrics.minutes, 122.0 / 60, accuracy: 1e-9)
        XCTAssertEqual(metrics.report, """
            T5 latency: no math phrases yet
            Whisper: 3.3x real time (last stop)
            Memory: 200 MB now, 240 MB peak
            CPU: 50% of one core
            Battery: 90% to 88% in 2 min
            Thermal: worst: fair
            Model: 47.3 MB
            """)
    }

    func testBatteryStartsAtTheFirstKnownLevel() {
        var metrics = Metrics()
        metrics.sample(time: 0, cpuSeconds: 0, memoryMB: 1, thermal: 9, battery: nil)
        XCTAssertEqual(metrics.rows[4].value, "unavailable")
        metrics.sample(time: 60, cpuSeconds: 0, memoryMB: 1, thermal: 0, battery: 0.5)
        XCTAssertEqual(metrics.batteryStart, 0.5)
        XCTAssertEqual(metrics.rows[5].value, "worst: critical")
    }

    func testDurationSeconds() {
        XCTAssertEqual(Duration.milliseconds(1500).seconds, 1.5, accuracy: 1e-12)
    }
}
