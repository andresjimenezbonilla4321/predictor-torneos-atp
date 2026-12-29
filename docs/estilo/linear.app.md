# Design Map

Medido en la portada de https://linear.app el 29-12-2026, a 1440 × 900. Solo se copian ideas y medidas: ni logotipo, ni textos, ni imágenes.

## Spacing Scale
4px, 6px, 8px, 12px, 20px, 24px, 32px, 128px (base 4px; 128px between sections)

## Font Hierarchy
- hero: 44px, weight 590, Inter Variable
- h2: 32px, weight 590, Inter Variable
- h3: 24px, weight 590, Inter Variable
- lead: 18px, weight 400, Inter Variable
- body: 15px, weight 400, Inter Variable
- ui: 13px, weight 400-510, Inter Variable

## Color Palette
- background: `#08090a`
- panel: `#0f1011`
- raised: `#1c1c1f`
- border: `#23252a`
- text-primary: `#f7f8f8`
- text-secondary: `#d0d6e0`
- text-tertiary: `#8a8f98`
- text-quaternary: `#62666d`
- button: `#e5e5e6`
- brand: `#5e6ad2`
- link: `#828fff`

## Image Ratios
- none measured: the hero is built in HTML, not with images

## Component Tokens
- radius: 4px, 6px, 8px, 12px, 9999px
- edge: `inset 0 0 0 1px rgba(255,255,255,0.08)`
- menu links: 13px, 32px tall, 12px side padding, `#8a8f98`
- colour change on hover: 0.1s-0.16s

---

# Taste DNA

### Four greys do the work of colour
- **Trigger**: When a dense screen needs hierarchy
- **Decision**: Chose four fixed text greys over coloured headings and badges
- **Reason**: Readers sort by brightness faster than by hue, so the eye lands on the number before its label
- **Evidence**: #f7f8f8, #d0d6e0, #8a8f98, #62666d; 84 of about 190 sampled texts use #8a8f98; 35 use #f7f8f8

### The main button is off-white, not the brand colour
- **Trigger**: When one action per screen has to stand out
- **Decision**: Chose a #e5e5e6 pill with #08090a text over an indigo #5e6ad2 button
- **Reason**: On black, the lightest shape is found first; the brand hue stays free to mean something
- **Evidence**: Sign up and Get started: #e5e5e6, radius 9999px, 32px and 40px tall; indigo never fills a button in the capture

### Hairlines instead of shadows
- **Trigger**: When panels must separate from a #08090a page
- **Decision**: Chose 1px borders at 5-8 % white over elevation shadows
- **Reason**: A dark shadow on black cannot be seen; a faint line marks the edge without adding a box to read
- **Evidence**: borders #23252a and rgba(255,255,255,.08); inset 0 0 0 1px rgba(255,255,255,.08) on 5 elements

### Small type, medium weight
- **Trigger**: When labels, menus and data share one view
- **Decision**: Chose 13px at 400-510 with -0.13px tracking over 16px text with 700 headings
- **Reason**: People scan these screens many times a day; small steps in weight keep the place without shouting
- **Evidence**: 78 texts at 13px, the most used size; weights 400, 510 and 590; no 700; h1 is only 44px
