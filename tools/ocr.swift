// On-device text recognition with Apple's Vision framework (no network).
// Usage: ocr <image.png>  -> one line per text box: minX  top  maxX  bottom  text  (0..1, top-left origin)
import Foundation
import Vision
import AppKit

let url = URL(fileURLWithPath: CommandLine.arguments[1])
guard let img = NSImage(contentsOf: url),
      let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { exit(1) }
let req = VNRecognizeTextRequest()
req.recognitionLevel = .accurate
req.recognitionLanguages = ["fr-FR", "en-US"]
req.usesLanguageCorrection = false
try VNImageRequestHandler(cgImage: cg).perform([req])
for obs in (req.results ?? []) {
    guard let t = obs.topCandidates(1).first else { continue }
    let b = obs.boundingBox
    print(String(format: "%.4f\t%.4f\t%.4f\t%.4f\t", b.minX, 1 - b.maxY, b.maxX, 1 - b.minY) + t.string)
}
