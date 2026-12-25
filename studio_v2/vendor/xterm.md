# xterm.js

The terminal of the code view: [xterm.js](https://xtermjs.org) (MIT, see `xterm.LICENSE`) as one file, with the add-ons for its size and for links.
Those for the clipboard and for pictures are left out on purpose: a program in the terminal must not write there. `xterm.css` is the file of the
package, as it is. KVDeck serves it itself and loads it only when a terminal opens. Nothing is fetched from the net.

- Size: 347,327 bytes
- sha256: `7bae295aa5993b0f89b6a0501f3fbb0337fbef7afe677ffaefe2df151754face`
- `xterm.css`: 7,112 bytes, sha256 `854a7c0fb70e8b1a083c16797ab827299fb18744f5ad34f227b48337e33293c6`

## Making it again

In an empty folder: `package.json` with the versions below, `entry.js` as below, then

    npm install --ignore-scripts --save-exact
    npx esbuild entry.js --bundle --minify --format=esm --target=firefox115,chrome110,safari16 --legal-comments=none --outfile=xterm.js

| Package | Version | Checksum in the npm registry |
|---|---|---|
| @xterm/addon-fit | 0.11.0 | `sha512-jYcgT6xtVYhnhgxh3QgYDnnNMYTcf8ElbxxFzX0IZo+vabQqSPAjC3c1wJrKB5E19VwQei89QCiZZP86DCPF7g==` |
| @xterm/addon-web-links | 0.12.0 | `sha512-4Smom3RPyVp7ZMYOYDoC/9eGJJJqYhnPLGGqJ6wOBfB8VxPViJNSKdgRYb8NpaM6YSelEKbA2SStD7lGyqaobw==` |
| @xterm/xterm | 6.0.0 | `sha512-TQwDdQGtwwDt+2cgKDLn0IRaSxYu1tSUjgKarSDkUM0ZNiSRXFpjxEsvc/Zgc5kq5omJ+V0a8/kIM2WD3sMOYg==` |
| esbuild | 0.28.2 | `sha512-HKVLS8dvII+xoKW9kmqxbRKrnWEXfJJr/FZhhJmiqIB0e053QNYFqOBouTMO/k5sID4MvCiUCvv8b9M4h32wIA==` |
| @esbuild/linux-x64 | 0.28.2 | `sha512-4xTZr1FUmSoQW4XIWmit3tzQrUTZM+N3P0XV8xROKYF50XfI7xeO90+1bZvNwxIufQ9hDQVRJH5YhgPVF8A/HQ==` |

`entry.js`:

```js
export { Terminal } from "@xterm/xterm";
export { FitAddon } from "@xterm/addon-fit";
export { WebLinksAddon } from "@xterm/addon-web-links";
```
