---
name: puzzle-web-ui
description: Build or review the PieceSpot Next.js interface, interaction, motion, and local persistence.
---

# PieceSpot Web UI

- Treat the app as a workbench: the puzzle image dominates the composition. Use a single clear next action, concise French copy and the word « puzzle », never « session » in UI.
- Keep on-screen search and error messages in plain French. Put model names and technical diagnostics in the browser console.
- Build the primary journey on mobile and desktop: choose the reference image, take or import one piece photo at a time, show the actual cutout, preview ranked placements, navigate between them and confirm. Support retaking a photo and empty/error/loading states without discarding existing work.
- Use responsive coordinates relative to the real reference image, not its padded container; move and rotate the actual cutout. Animate original → cutout → candidate without fake progress. Prefer CSS/WAAPI transforms and opacity, a lightweight dependency only if necessary, and respect reduced motion.
- Persist image blobs and confirmed placements in IndexedDB. A new puzzle replaces the active one only after valid import and user confirmation if work exists. Keep all user photos on-device. No accounts, telemetry, upload APIs, remote fonts or third-party calls tied to images.
- Test navigation, data restore after reload, candidate switching/confirmation, failed import, reset cancellation and keyboard/reduced motion. Review mobile and desktop screenshots and check the network and console. Do not equate mocked E2E interactions with actual model inference.
