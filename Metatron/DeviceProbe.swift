import Foundation
import UIKit

/// Readings for the Metrics tab. iOS has no per-app energy figure, so battery level and thermal state stand in.
enum DeviceProbe {
    /// The app's physical footprint, the figure Xcode's memory gauge shows.
    static func memoryMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Double(info.phys_footprint) / 1_000_000 : 0
    }

    /// CPU time used by every thread of the app so far.
    static func cpuSeconds() -> Double {
        var time = timespec()
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time)
        return Double(time.tv_sec) + Double(time.tv_nsec) / 1e9
    }

    /// Battery level from 0 to 1, or nil where iOS doesn't report one (the simulator).
    @MainActor static func battery() -> Float? {
        UIDevice.current.isBatteryMonitoringEnabled = true
        let level = UIDevice.current.batteryLevel
        return level < 0 ? nil : level
    }

    /// Size on disk of the bundled T5 encoder and decoder.
    static let modelMB: Double? = {
        let models = ["T5Encoder", "T5Decoder"].compactMap { Bundle.main.url(forResource: $0, withExtension: "mlmodelc") }
        guard !models.isEmpty else { return nil }
        let files = models.flatMap { model in
            FileManager.default.enumerator(at: model, includingPropertiesForKeys: [.fileSizeKey])?
                .compactMap { $0 as? URL } ?? []
        }
        let bytes = files.compactMap { try? $0.resourceValues(forKeys: [.fileSizeKey]).fileSize }.reduce(0, +)
        return Double(bytes) / 1_000_000
    }()
}
