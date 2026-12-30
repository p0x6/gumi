// Draws a simple 1024x1024 app icon and writes it as a PNG.
// Used only by build.sh; if it fails, the app is built without an icon.
import Cocoa

let arguments: [String] = CommandLine.arguments
guard arguments.count >= 2 else {
    print("usage: make-icon <output.png>")
    exit(2)
}
let size: Int = 1024
guard let rep: NSBitmapImageRep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: size, pixelsHigh: size,
                                                   bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                                   colorSpaceName: NSColorSpaceName.deviceRGB, bytesPerRow: 0, bitsPerPixel: 0),
      let context: NSGraphicsContext = NSGraphicsContext(bitmapImageRep: rep) else {
    print("could not create the bitmap")
    exit(1)
}
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = context

// Rounded dark tile.
let tile: NSRect = NSRect(x: 100, y: 100, width: 824, height: 824)
NSColor(calibratedRed: 0.10, green: 0.13, blue: 0.20, alpha: 1.0).setFill()
NSBezierPath(roundedRect: tile, xRadius: 185, yRadius: 185).fill()

// Seven dots: one in the middle and six around it.
let centre: NSPoint = NSPoint(x: 512, y: 512)
let ring: CGFloat = 215
let dot: CGFloat = 78
NSColor(calibratedRed: 0.45, green: 0.85, blue: 0.75, alpha: 1.0).setFill()
NSBezierPath(ovalIn: NSRect(x: centre.x - dot, y: centre.y - dot, width: dot * 2, height: dot * 2)).fill()
NSColor(calibratedRed: 0.93, green: 0.95, blue: 0.98, alpha: 1.0).setFill()
for index: Int in 0..<6 {
    let angle: CGFloat = CGFloat(index) * CGFloat.pi / 3.0 + CGFloat.pi / 6.0
    let x: CGFloat = centre.x + ring * cos(angle)
    let y: CGFloat = centre.y + ring * sin(angle)
    NSBezierPath(ovalIn: NSRect(x: x - dot, y: y - dot, width: dot * 2, height: dot * 2)).fill()
}

context.flushGraphics()
NSGraphicsContext.restoreGraphicsState()

guard let png: Data = rep.representation(using: NSBitmapImageRep.FileType.png, properties: [:]) else {
    print("could not encode the PNG")
    exit(1)
}
do {
    try png.write(to: URL(fileURLWithPath: arguments[1]))
} catch {
    print("could not write \(arguments[1]): \(error.localizedDescription)")
    exit(1)
}
