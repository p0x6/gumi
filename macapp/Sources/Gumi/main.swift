import Cocoa

// A closed pipe must never kill the app (the service's stdin is a pipe).
signal(SIGPIPE, SIG_IGN)

// This file runs on the main thread; assumeIsolated tells the compiler so.
MainActor.assumeIsolated {
    let gumiApplication: NSApplication = NSApplication.shared
    let gumiDelegate: AppDelegate = AppDelegate()
    gumiApplication.delegate = gumiDelegate
    withExtendedLifetime(gumiDelegate) {        // the application does not keep its delegate alive
        gumiApplication.run()
    }
}
