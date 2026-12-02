# Delacroix

Delacroix learns word associations through Hebbian co-activation and maps them in Woelfel?s signed Galileo space. The full eigendecomposition retains negative eigenvalues as imaginary coordinate axes and uses them in signed distances and movement. The geometry uses no cosine normalization.

## Run on Windows

Download **delacroix.exe** from the [latest release](https://github.com/NathansDomainSolutions/Delacroix/releases/latest). The built-in sample is ready on first launch. Import TXT, Markdown, or DOCX files under **Settings ? Training data** to train on your own corpus.

- Open **Next-word predictions** in Conversation and type the beginning of a sentence. Delacroix ranks up to five next words from learned word order.
- Click a concept to highlight its associations in the map. Highlights stay visible until you change or clear them. **Explore related** uses the highlighted associations as the next selection.
- Drag the map to rotate, scroll to zoom, right-drag to pan, and double-click to reset.
- Save a **.delacroix** state to keep your model. The app can also open compatible **.annie** and **.galileo** states.

[Model details and source build](delacroix-rs/README.md)
