import Foundation
import NaturalLanguage

let tagger = NLTagger(tagSchemes: [.lexicalClass])
while let line = readLine() {
    autoreleasepool {
        let tokens = line.components(separatedBy: " ")
        tagger.string = line
        tagger.setLanguage(.english, range: line.startIndex..<line.endIndex)
        var index = line.startIndex
        var tags = [String]()
        for token in tokens {
            let tag = tagger.tag(at: index, unit: .word, scheme: .lexicalClass).0
            tags.append(tag?.rawValue ?? "Unknown")
            let end = line.index(index, offsetBy: token.count)
            if end != line.endIndex { index = line.index(after: end) }
        }
        print(tags.joined(separator: " "))
    }
}
