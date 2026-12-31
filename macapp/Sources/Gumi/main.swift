import Cocoa

// A closed pipe must never kill the app (the service's stdin is a pipe).
signal(SIGPIPE, SIG_IGN)

let gumiApplication: NSApplication = NSApplication.shared
let gumiDelegate: AppDelegate = AppDelegate()   // top-level constant: stays alive for the whole run
gumiApplication.delegate = gumiDelegate
gumiApplication.run()
