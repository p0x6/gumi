import Cocoa

// A closed pipe must never kill the app (the service's stdin is a pipe).
signal(SIGPIPE, SIG_IGN)

let swarmApplication: NSApplication = NSApplication.shared
let swarmDelegate: AppDelegate = AppDelegate()   // top-level constant: stays alive for the whole run
swarmApplication.delegate = swarmDelegate
swarmApplication.run()
