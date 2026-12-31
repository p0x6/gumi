import Cocoa
import ServiceManagement

// The only file that touches ServiceManagement, so a compile problem here is easy to fix.
enum LoginItemBridge {
    static func isEnabled() -> Bool {
        return SMAppService.mainApp.status == SMAppService.Status.enabled
    }

    static func set(_ enabled: Bool) -> String? {
        do {
            if enabled {
                if SMAppService.mainApp.status != SMAppService.Status.enabled {
                    try SMAppService.mainApp.register()
                }
            } else {
                if SMAppService.mainApp.status == SMAppService.Status.enabled {
                    try SMAppService.mainApp.unregister()
                }
            }
            return nil
        } catch {
            return error.localizedDescription
        }
    }
}
