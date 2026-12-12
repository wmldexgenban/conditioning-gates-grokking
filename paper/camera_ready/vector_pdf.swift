// PDF renderer for the vector commands in draw.cjs. Coordinates start at top left.
import Foundation
import CoreGraphics
import CoreText

struct Part: Decodable {
    let text: String, size: CGFloat, shift: CGFloat
    init(from decoder: Decoder) throws {
        var a = try decoder.unkeyedContainer()
        text = try a.decode(String.self)
        size = try a.decode(CGFloat.self)
        shift = try a.decode(CGFloat.self)
    }
}
struct Op: Decodable {
    let kind: String, fill: String
    let x, y, w, h, width: CGFloat?
    let stroke, anchor: String?
    let points: [[CGFloat]]?, dash: [CGFloat]?
    let parts: [Part]?, weight: Int?, vertical: Bool?
}
struct Figure: Decodable {
    let file: String, w, h, pt: CGFloat, ops: [Op]
}
func color(_ hex: String) -> CGColor {
    let rgb = Int(hex.dropFirst(), radix: 16)!
    let components = [16, 8, 0].map { CGFloat((rgb >> $0) & 255) / 255 }
    return CGColor(colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!, components: components + [1])!
}
func label(_ op: Op, _ ctx: CGContext) {
    ctx.saveGState()
    defer { ctx.restoreGState() }
    ctx.translateBy(x: op.x!, y: op.y!)
    if op.vertical! { ctx.rotate(by: -.pi / 2) }
    ctx.scaleBy(x: 1, y: -1)
    ctx.textMatrix = .identity
    let face = op.weight! >= 600 ? "HelveticaNeue-Bold" : (op.weight! == 500 ? "HelveticaNeue-Medium" : "HelveticaNeue")
    let str = NSMutableAttributedString(string: "")
    for part in op.parts! {
        let font = CTFontCreateWithName(face as CFString, part.size, nil)
        str.append(NSAttributedString(string: part.text, attributes: [
            NSAttributedString.Key(kCTFontAttributeName as String): font,
            NSAttributedString.Key(kCTForegroundColorAttributeName as String): color(op.fill),
            NSAttributedString.Key(kCTBaselineOffsetAttributeName as String): -part.shift
        ]))
    }
    let line = CTLineCreateWithAttributedString(str)
    let width = CGFloat(CTLineGetTypographicBounds(line, nil, nil, nil))
    let offset: CGFloat = op.anchor == "end" ? -width : (op.anchor == "middle" ? -width/2 : 0)
    ctx.textPosition = CGPoint(x: offset, y: 0)
    CTLineDraw(line, ctx)
}
func render(_ f: Figure) throws {
    let scale = f.pt/f.w
    var page = CGRect(x: 0, y: 0, width: f.pt, height: scale*f.h)
    let buffer = NSMutableData()
    let ctx = CGContext(consumer: CGDataConsumer(data: buffer)!, mediaBox: &page, nil)!
    ctx.beginPDFPage(nil)
    ctx.translateBy(x: 0, y: page.height)
    ctx.scaleBy(x: scale, y: -scale)
    ctx.setLineCap(.round)
    ctx.setLineJoin(.round)
    for op in f.ops {
        if op.kind == "text" { label(op, ctx); continue }
        ctx.beginPath()
        if let pts = op.points {
            ctx.addLines(between: pts.map { CGPoint(x: $0[0], y: $0[1]) })
            if op.fill != "none" { ctx.closePath() }
        } else {
            let box = CGRect(x: op.x!, y: op.y!, width: op.w!, height: op.h!)
            if op.kind == "ellipse" { ctx.addEllipse(in: box) } else { ctx.addRect(box) }
        }
        let filled = op.fill != "none"
        if filled { ctx.setFillColor(color(op.fill)) }
        if let stroke = op.stroke, stroke != "none" {
            ctx.setLineDash(phase: 0, lengths: op.dash ?? [])
            ctx.setStrokeColor(color(stroke))
            ctx.setLineWidth(op.width!)
            ctx.drawPath(using: filled ? .fillStroke : .stroke)
        } else { ctx.fillPath() }
    }
    ctx.endPDFPage()
    ctx.closePDF()
    try (buffer as Data).write(to: URL(fileURLWithPath: f.file), options: .atomic)
}
let figures = try JSONDecoder().decode([Figure].self, from: FileHandle.standardInput.readDataToEndOfFile())
for figure in figures { try render(figure) }
