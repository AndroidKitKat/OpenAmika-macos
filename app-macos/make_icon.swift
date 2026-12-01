// Copyright (c) 2026 MekaHime Inc.
// SPDX-License-Identifier: MIT
//
// OpenAmika.app's icon, drawn here (no artwork of hers: her art is MekaHime's and stays out of the app): a white
// cherry blossom on a pink-to-violet rounded square, in every size an .iconset needs. app-macos/build.py compiles
// this and turns the folder into OpenAmika.icns with iconutil.
//
//   swiftc -o make_icon make_icon.swift && ./make_icon OpenAmika.iconset
import AppKit

func draw(_ pixels: Int) -> Data {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels, bitsPerSample: 8,
                               samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                               bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let context = NSGraphicsContext.current!.cgContext
    let scale = CGFloat(pixels) / 1024
    context.scaleBy(x: scale, y: scale)

    // the macOS icon grid: an 824-point rounded square in a 1024 canvas, with a soft shadow below it
    let plate = CGRect(x: 100, y: 100, width: 824, height: 824)
    let shape = CGPath(roundedRect: plate, cornerWidth: 185, cornerHeight: 185, transform: nil)
    context.saveGState()
    context.setShadow(offset: CGSize(width: 0, height: -10), blur: 28, color: NSColor(white: 0, alpha: 0.28).cgColor)
    context.addPath(shape)
    context.setFillColor(NSColor.white.cgColor)
    context.fillPath()
    context.restoreGState()
    context.saveGState()
    context.addPath(shape)
    context.clip()
    let colors = [NSColor(srgbRed: 1.00, green: 0.64, blue: 0.79, alpha: 1).cgColor,
                  NSColor(srgbRed: 0.55, green: 0.40, blue: 0.95, alpha: 1).cgColor] as CFArray
    let gradient = CGGradient(colorsSpace: CGColorSpace(name: CGColorSpace.sRGB), colors: colors,
                              locations: [0, 1])!
    context.drawLinearGradient(gradient, start: CGPoint(x: 512, y: 924), end: CGPoint(x: 512, y: 100), options: [])
    let shine = [NSColor(white: 1, alpha: 0.30).cgColor, NSColor(white: 1, alpha: 0).cgColor] as CFArray
    context.drawRadialGradient(CGGradient(colorsSpace: nil, colors: shine, locations: [0, 1])!,
                               startCenter: CGPoint(x: 380, y: 860), startRadius: 0,
                               endCenter: CGPoint(x: 380, y: 860), endRadius: 520, options: [])
    context.restoreGState()

    // five petals around the centre, each with the small notch at its tip that makes it a cherry blossom
    let centre = CGPoint(x: 512, y: 500)
    let length: CGFloat = 300, width: CGFloat = 125
    let petal = CGMutablePath()
    petal.move(to: .zero)
    petal.addCurve(to: CGPoint(x: -width, y: length * 0.72), control1: CGPoint(x: -width * 0.35, y: length * 0.12),
                   control2: CGPoint(x: -width * 1.25, y: length * 0.40))
    petal.addCurve(to: CGPoint(x: -width * 0.30, y: length), control1: CGPoint(x: -width * 0.85, y: length * 0.95),
                   control2: CGPoint(x: -width * 0.55, y: length))
    petal.addLine(to: CGPoint(x: 0, y: length * 0.86))
    petal.addLine(to: CGPoint(x: width * 0.30, y: length))
    petal.addCurve(to: CGPoint(x: width, y: length * 0.72), control1: CGPoint(x: width * 0.55, y: length),
                   control2: CGPoint(x: width * 0.85, y: length * 0.95))
    petal.addCurve(to: .zero, control1: CGPoint(x: width * 1.25, y: length * 0.40),
                   control2: CGPoint(x: width * 0.35, y: length * 0.12))
    petal.closeSubpath()
    context.saveGState()
    context.setShadow(offset: CGSize(width: 0, height: -8), blur: 22, color: NSColor(srgbRed: 0.35, green: 0.12,
                                                                                         blue: 0.45, alpha: 0.35).cgColor)
    context.beginTransparencyLayer(auxiliaryInfo: nil)
    for index in 0..<5 {
        context.saveGState()
        context.translateBy(x: centre.x, y: centre.y)
        context.rotate(by: CGFloat(index) * 2 * .pi / 5)
        context.addPath(petal)
        context.setFillColor(NSColor(srgbRed: 1, green: 0.98, blue: 0.99, alpha: 1).cgColor)
        context.fillPath()
        context.restoreGState()
    }
    context.endTransparencyLayer()
    context.restoreGState()
    // a pink heart of the flower, with five short stamens
    context.setStrokeColor(NSColor(srgbRed: 0.93, green: 0.42, blue: 0.62, alpha: 1).cgColor)
    context.setLineWidth(10)
    context.setLineCap(.round)
    for index in 0..<5 {
        let angle = CGFloat(index) * 2 * .pi / 5 + .pi / 5 + .pi / 2
        context.move(to: centre)
        context.addLine(to: CGPoint(x: centre.x + cos(angle) * 95, y: centre.y + sin(angle) * 95))
        context.strokePath()
        context.setFillColor(NSColor(srgbRed: 0.93, green: 0.42, blue: 0.62, alpha: 1).cgColor)
        context.fillEllipse(in: CGRect(x: centre.x + cos(angle) * 95 - 14, y: centre.y + sin(angle) * 95 - 14,
                                       width: 28, height: 28))
    }
    context.setFillColor(NSColor(srgbRed: 1.0, green: 0.62, blue: 0.76, alpha: 1).cgColor)
    context.fillEllipse(in: CGRect(x: centre.x - 48, y: centre.y - 48, width: 96, height: 96))
    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])!
}

let out = URL(fileURLWithPath: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "OpenAmika.iconset")
try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
for size in [16, 32, 128, 256, 512] {
    try draw(size).write(to: out.appendingPathComponent("icon_\(size)x\(size).png"))
    try draw(size * 2).write(to: out.appendingPathComponent("icon_\(size)x\(size)@2x.png"))
}
print("icon: \(out.path)")
