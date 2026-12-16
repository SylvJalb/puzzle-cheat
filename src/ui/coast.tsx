// The board, the phone preview and the flying pieces all sample this same 700 × 500 print.
export function Coast() {
  return <g id="coast" clipPath="url(#print-bounds)">
    <defs>
      <clipPath id="print-bounds"><rect width="700" height="500" /></clipPath>
      <linearGradient id="sky" x2="0" y2="1">
        <stop stopColor="#52B9DA" /><stop offset=".64" stopColor="#ABE6EA" /><stop offset="1" stopColor="#FFF1C7" />
      </linearGradient>
      <linearGradient id="sea" x2=".28" y2="1">
        <stop stopColor="#187F9D" /><stop offset=".46" stopColor="#13ADB5" /><stop offset="1" stopColor="#006B78" />
      </linearGradient>
      <linearGradient id="sun" x2=".14" y2="1">
        <stop stopColor="#FFCF55" /><stop offset="1" stopColor="#FFAC39" />
      </linearGradient>
      <g id="house">
        <path fill="#FFE3A0" d="M0 0h32v29H0z" />
        <path fill="#FFF8D6" d="M0 0 11-9 22 0v29H0z" />
        <path fill="#E75834" d="M-3 0 10-11h21L41 0H22L11-8 1 0z" />
        <path fill="#244B50" d="M5 6h4v6H5zm9 0h4v6h-4zM7 29V19a4 4 0 0 1 8 0v10zm18-22h4v6h-4z" />
      </g>
      <g id="umbrella-pine">
        <path fill="#593B27" d="M-7 121C4 70 0 52-41 22-4 42-1 67-14 3L-2 2 3 48Q24 13 47 15 0 51 9 121Z" />
        <path fill="#103F39" d="M-8 34C-25 16-58 45-82 31-87 28-83 23-81 19Q-103 6-84-5Q-78-15-62-14Q-58-34-31-30Q-18-43 5-33Q30-44 47-24Q71-24 75-10Q94-6 89 9Q85 24 61 19Q65 34 41 30Q13 19 9 38Z" />
        <path fill="#347041" d="M-92 3Q-83-16-62-14Q-57-33-31-30Q-15-46 5-33Q28-45 47-24Q70-25 75-10Q36-23 23-9Q13 1-13-7Q-34 7-51 1L-79 9Z" />
        <path fill="#7D9B3C" d="M-68-8Q-65-17-55-18Q-48-33-28-30Q-17-43 6-33Q-17-32-21-22Q-42-25-47-15Z" />
      </g>
      <path id="gull" fill="#19444C" d="M-22-5Q-8-7 0 1Q7-10 26-9Q10-6 1 7Q-7-2-22-5" />
      <g id="poppy">
        <path d="M0 1Q-9-5-7-22Q0-8 0-5Q1-22 13-27Q16-9 0 1" fill="#90A134" />
        <path fill="#F44828" d="M-7-22Q-20-20-21-33Q-5-41 0-27Q5-40 14-32Q19-21 2-20L-4-16Z" />
        <path fill="#FF9D37" d="M-12-34Q-3-41 2-33L9-35Q4-23-6-24Z" />
        <circle cx="-4" cy="-24" r="3" fill="#582B26" />
      </g>
    </defs>

    <path fill="url(#sky)" d="M0 0h700v280H0z" />
    <circle fill="url(#sun)" cx="380" cy="116" r="74" />
    <path fill="#FFF9DD" d="M-10 84Q14 61 45 67Q60 31 105 53Q124 47 143 59Q187 53 198 73Q216 76 236 84H-10ZM504 55Q522 44 546 47Q575 17 595 38Q626 29 642 51L686 57ZM162 172Q194 159 213 161Q231 137 264 155Q285 152 307 169L414 173Z" />
    <path fill="#FFF5D4" opacity=".8" d="m-2 118 132-3 39 5H-2Zm285 77 103-5 72 4zm183-93 72-4 38 6H442Z" />
    <use href="#gull" transform="translate(255 77) rotate(-8)" />
    <use href="#gull" transform="translate(305 49) rotate(8) scale(.63)" />
    <use href="#gull" transform="translate(280 111) rotate(13) scale(.45)" />

    {/* Distant headlands and the village. */}
    <path fill="#8ABDBA" d="M134 264 210 223 249 228 284 219 323 230 345 243 384 226 413 225 475 195 531 213 552 190 698 228V280H134Z" />
    <path fill="#5996A4" d="M0 220 168 208 237 244 275 243 310 258 348 269H0ZM322 270 372 248 422 245 465 220 496 219 511 196 542 207 588 254 698 237V279Z" />
    <path fill="url(#sea)" d="M0 268h700v232H0z" />
    <path fill="#B5F1DB" d="m245 274 154-3-15 4zm128 14 112-4-1 4zm-98 45 53-4 32 3zm9-30 52-3 25 4zm-50 93 227-7-80 8-59-3zm269-42 91-6-19 6zm-66 78 173-8-57 8z" />
    <path fill="#286469" d="M407 265 449 250 485 252 518 228 585 210 682 214 715 317 582 322 526 292 495 289 473 268Z" />
    <path fill="#DC7447" d="M472 265 527 237 578 197 660 185 711 244V332L655 329 615 294 575 289 563 263 534 274 519 268Z" />
    <path fill="#FFC069" d="M510 257 577 202 611 217 580 236 622 220 588 270 560 252 529 267Z" />
    <path fill="#3E723C" d="M488 254V223Q497 177 499 238L505 232Q505 207 511 202L516 229 590 186 718 119V239L648 224 593 224 530 241Z" />
    <use href="#house" transform="translate(511 231) scale(.74)" />
    <use href="#house" transform="translate(540 208) scale(.86)" />
    <use href="#house" transform="translate(555 228)" />
    <use href="#house" transform="translate(590 211) scale(.94)" />
    <use href="#house" transform="translate(620 187) scale(1.05)" />
    <path fill="#143F3B" d="M567 304 626 293 685 211 709 223V339L624 331Z" />
    <path fill="#F0A151" d="M590 296 638 270 653 253 672 249 700 234V312L671 300 651 326 637 303Z" />
    <use href="#umbrella-pine" transform="translate(665 89) rotate(5) scale(1.34)" />
    <use href="#umbrella-pine" transform="translate(555 149) rotate(-10) scale(.65)" />

    {/* Striped lighthouse and keeper's cottage. */}
    <path fill="#17423B" d="M-1 201Q5 149 53 168Q67 144 99 177L109 251 0 264Z" />
    <path fill="#F6AA58" d="M-2 222 72 232 94 204 170 219 211 231 246 276 278 288 291 312 316 330 346 337 319 360 0 416Z" />
    <path fill="#D95D33" d="M0 264 65 240 136 265 165 258 243 292 255 313 171 282 134 294 220 310 252 356 120 361 0 435Z" />
    <path fill="#873F32" d="m154 300 33 32-16 30 55-32 31 12 23-23 17 10 5 31-173 58Z" />
    <path fill="#174950" d="M-4 287 61 261 78 292 97 294 142 336 190 348 203 367 231 356 266 365 298 340 333 356 358 358 342 373 288 380 255 395 173 398 69 440-3 471Z" />
    <path fill="#22817B" d="m69 311 60 41 19 29-34-16-38 2zm132 57 26-9 19 26-29-8-28 11z" />
    <path fill="#FFF1C8" d="M114 245 132 112 170 112 187 245Z" />
    <path fill="#F24A27" d="m130 126 43 0 5 33-53 0Zm-9 63 60 0 4 31-69 0Z" />
    <path fill="#342F3A" opacity=".22" d="M158 113 170 113 187 245 162 245 167 220Z" />
    <path fill="#173B43" d="M145 145v-8a4 4 0 0 1 8 0v8zm-3 36v-10a4 4 0 0 1 8 0v10zm-1 30v-10a4 4 0 0 1 8 0v10zm9 35v-15a6 6 0 0 1 12 0v15zM121 105h60v6H121zM126 111h50l-5 7h-40zM133 79h35v27h-35Z" />
    <path fill="#FFC954" d="M136 82h7v19h-7zm10 0h9v19h-9zm12 0h6v19h-6z" />
    <path d="M123 105V95h56v10M128 95v10m44-10v10M151 62V49" fill="none" stroke="#193F40" strokeWidth="2.4" />
    <path fill="#E83D21" d="m126 79 4-6 21-14 20 14 5 6Z" />
    <path fill="#AB3921" d="m151 59 20 14 5 6h-15Z" />
    <circle cx="151" cy="58" r="3" fill="#1B4345" />
    <use href="#house" transform="translate(53 209) scale(1.65 1.55)" />
    <use href="#house" transform="translate(190 223) scale(1.12 1)" />
    <path fill="#456E33" d="M0 258Q13 229 40 242Q64 224 85 246Q111 214 143 248L203 245Q222 239 248 269L169 263 94 268Z" />
    <path fill="#EFC165" d="M151 242Q127 251 183 263T222 300L252 327 214 304Q209 282 182 276T151 242" />
    <use href="#umbrella-pine" transform="translate(12 147) rotate(-8) scale(.86)" />

    {/* Sailboat, wake and reflections. */}
    <path fill="#50D8C8" d="m219 403 207-8-62 12-29-1-31 6zm-41 26 116-6 30 4-62 1zm137 40 79-8 113 6-84 1zm174-66 99-7 65-19-24 18-98 10Zm-18 40 66-4 71 3-99 4z" />
    <path fill="#FFF5D5" d="m253 379 99-14 28 3-30 4-34 2-45 9zm85 44 105-9-38 9zm62-41 102-1 110-12-132 18zm79 12 28-3-7 3zm-117 51 43-3-8 4zm-50-147 47-3-2 3zm280 42 100-6-29 5z" />
    <path d="M454 273v104" stroke="#1B3B40" strokeWidth="3" />
    <path fill="#FFF9D9" d="M450 278 449 362 396 363Q433 324 450 278ZM460 294Q488 330 494 365L461 361Z" />
    <path fill="#FFBE57" d="M449 298 449 362 429 362ZM461 313 475 363 461 361Z" />
    <path fill="#E74B27" d="M456 280v-13l26 7Zm-66 90 114-4-8 9-91 3Z" />
    <path fill="#153C46" d="m398 375 99-4-9 11-71 2Z" />
    <path fill="#FBC266" d="m415 392 69-2-33 5 25 6-47-1 24-5zm17 17 22-4 14 3zm2 10 28-1-13 4z" />
    <path fill="#C0EFE1" d="m549 462 63-4 3 4zm-182-41 11 2-34 2zm-66 34 55-5 20 3zm78 34 116-12-5 5zm132-115 30-7 18 2z" />

    {/* Wildflowers on the near clifftop. */}
    <path fill="#154A39" d="M0 499V331Q58 344 84 391Q113 370 140 411Q167 409 195 457Q239 443 264 472Q305 445 347 502ZM517 507Q537 471 567 485Q575 441 617 457Q614 411 653 413Q662 363 704 363V510Z" />
    <path fill="#589038" d="M0 430 25 417 30 392 52 421 97 410 81 431 128 424 105 458 162 442 153 467 224 495 0 508ZM547 501 609 467 612 433 640 455 680 390 677 428 700 413V501Z" />
    {[[45,404,1.3],[81,434,.9],[20,453,.86],[126,467,1.3],[169,476,.73],[208,496,1.13],
      [59,493,1.4],[267,496,.8],[590,493,.7],[632,482,1.3],[672,445,1],[704,411,1.3],[690,498,1.18]]
      .map(([x,y,s]) => <use key={x} href="#poppy" transform={`translate(${x} ${y}) rotate(${x%36-18}) scale(${s})`} />)}
  </g>;
}
