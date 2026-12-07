/// The Metrics tab for one document: T5 latency, Whisper speed, memory, CPU, battery and heat, measured on the phone.
public struct Metrics: Equatable, Sendable {
    /// `ProcessInfo.ThermalState` raw values, in order.
    public static let thermalNames = ["nominal", "fair", "serious", "critical"]

    public let modelMB: Double?
    /// Seconds of audio per second of work in the last final pass.
    public var whisperSpeed: Double?
    public private(set) var latenciesMS: [Double] = []
    public private(set) var memoryMB = 0.0
    public private(set) var peakMemoryMB = 0.0
    public private(set) var cpuPercent = 0.0
    public private(set) var worstThermal = 0
    public private(set) var batteryStart: Float?
    public private(set) var battery: Float?
    public private(set) var minutes = 0.0
    private var startTime: Double?
    private var lastTime: Double?
    private var lastCPU = 0.0

    public init(modelMB: Double? = nil) {
        self.modelMB = modelMB
    }

    public mutating func addLatency(ms: Double) {
        latenciesMS.append(ms)
    }

    /// One reading. `time` and `cpuSeconds` are clocks in seconds; only their change since the last reading counts.
    public mutating func sample(time: Double, cpuSeconds: Double, memoryMB: Double, thermal: Int, battery: Float?) {
        if let lastTime, time > lastTime {
            cpuPercent = (cpuSeconds - lastCPU) / (time - lastTime) * 100
        }
        lastTime = time
        lastCPU = cpuSeconds
        let start = startTime ?? time
        startTime = start
        minutes = (time - start) / 60
        self.memoryMB = memoryMB
        peakMemoryMB = max(peakMemoryMB, memoryMB)
        worstThermal = max(worstThermal, thermal)
        if batteryStart == nil { batteryStart = battery }
        self.battery = battery
    }

    public var meanMS: Double? {
        latenciesMS.isEmpty ? nil : latenciesMS.reduce(0, +) / Double(latenciesMS.count)
    }

    public var medianMS: Double? { latenciesMS.isEmpty ? nil : percentile(0.5) }
    public var p95MS: Double? { latenciesMS.isEmpty ? nil : percentile(0.95) }

    /// Nearest rank: the smallest sample with at least `fraction` of the samples at or below it. Needs a sample.
    private func percentile(_ fraction: Double) -> Double {
        let sorted = latenciesMS.sorted()
        // The epsilon keeps 0.95 * 20 = 19.000000000000004 from rounding up to rank 20.
        return sorted[max(Int((fraction * Double(sorted.count) - 1e-9).rounded(.up)), 1) - 1]
    }

    /// Label and value for each line of the tab, in order.
    public var rows: [(label: String, value: String)] {
        let latency = latenciesMS.isEmpty ? "no math phrases yet"
            : "\(latenciesMS.count) phrases: mean \(whole(latenciesMS.reduce(0, +) / Double(latenciesMS.count))) ms, "
                + "median \(whole(percentile(0.5))) ms, p95 \(whole(percentile(0.95))) ms"
        let batteryText = batteryStart.flatMap { start in
            battery.map { "\(whole(Double(start) * 100))% to \(whole(Double($0) * 100))% in \(whole(minutes)) min" }
        }
        return [
            ("T5 latency", latency),
            ("Whisper", whisperSpeed.map { "\(tenths($0))x real time (last stop)" } ?? "after the first pause"),
            ("Memory", "\(whole(memoryMB)) MB now, \(whole(peakMemoryMB)) MB peak"),
            ("CPU", "\(whole(cpuPercent))% of one core"),
            ("Battery", batteryText ?? "unavailable"),
            ("Thermal", "worst: \(Self.thermalNames[min(worstThermal, 3)])"),
            ("Model", modelMB.map { "\(tenths($0)) MB" } ?? "unknown")
        ]
    }

    /// The rows as plain text, for pasting into slides.
    public var report: String {
        rows.map { "\($0.label): \($0.value)" }.joined(separator: "\n")
    }

    private func whole(_ value: Double) -> String { String(Int(value.rounded())) }
    private func tenths(_ value: Double) -> String { String(Double(Int((value * 10).rounded())) / 10) }
}

public extension Duration {
    var seconds: Double {
        Double(components.seconds) + Double(components.attoseconds) / 1e18
    }
}
