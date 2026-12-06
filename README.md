### What
Personal book reader made with T3 and Neon

A chance to chew through that piles of EPUB

### How
TTS + WebUI

(made with T3 and Neon)


### Features

 - Customize pronunciation with `phonemes.json`
```
eg. "FireDoor Pavlovich KeyRamenZov" ->

"Fyodor": "[Fyodor](/fjˈɔːdə/)",
"Pavlovich": "[Pavlovich](/pˈɑːvləvɪʧ/)",
"Karamazov": "[Karamazov](/kˌaɹəmˈɑːzɒv/)",
```
 - `Auto Scan` button to find these words
 ```
 Will return all non-standard words and CAPITALs
 ```

 - Personal "cloud": add your .git in `vault/`, then a `PUSH` button will show up in the menu

 ```
vault/
├── settings.json
├── phonemes.json            // word pronunciations (Global)
└── books/
    ├── Book Name.epub        // book
    └── Book Name.json        // word pronunciations (overrides Global)
 ```


### Next Ideas
 - PDF
 - `codeshape` but for books?
 - more tones for different books: story telling, futuristic/odd, classic, documentory
 - different voice for different charactor ('d be fun figuring out who's talking)


### Fixed (but still observing)
 - common pitfalls when EPUB is auto converted
 - handling non-standard english, eg "FireDoor Pavlovich KeRaMeZov"
 - odd sentences lile "soon, soon" or "I... don't... think"

