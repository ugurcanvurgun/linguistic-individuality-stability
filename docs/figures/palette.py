"""Single source of the figure palette (warm; author decision 30 Nov 2026). Run this file to draw the swatch.
Checked with a color-vision simulation (protan, deutan, tritan) and in grayscale: neighboring colors differ by at least
about 19 CIELAB units under every simulation, and by at least 17 lightness units in grayscale."""
OWN = "#8C2C14"        # match to own pattern; the person share (brick red)
CONVERSATION = "#C95A38"  # the conversation share (clay)
PARTNER = "#E3A72F"    # match to partner; the partner share (amber)
SHUFFLED = "#8C7E70"   # shuffled order (warm gray, dotted)
RESIDUAL = "#E8DED2"   # the noise share (sand)
LIGHT, GRID, FAINT = "#DDD3C8", "#F1EBE3", "#F7F2EC"
INK, MUTED, EDGE = "#2B2118", "#6F6256", "#8C7E70"
OWN_TINT, PARTNER_TINT, PARTNER_TEXT = "#F3DDD3", "#FFF6DC", "#8A5A00"
CALL_LIGHT = "#E39A7E"  # "this one call" in the shares figure (version 11): lighter than OWN, more saturated than RESIDUAL
HOSTS = "#2F6F73"   # source accent: podcast hosts (the second dataset) against callers (brick), used where two datasets share a figure; marker shapes also differ

if __name__ == "__main__":
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = [("own / person", OWN), ("conversation", CONVERSATION), ("partner", PARTNER), ("noise", RESIDUAL),
             ("shuffled order", SHUFFLED), ("light line", LIGHT), ("ink", INK), ("muted text", MUTED)]
    fig, axs = plt.subplots(2, 1, figsize=(8, 3.6), gridspec_kw={"height_ratios": [1, 0.35]})
    ax = axs[0]
    for i, (n, c) in enumerate(items):
        ax.add_patch(plt.Rectangle((i, 0), 0.92, 1, color=c))
        ax.text(i + 0.46, -0.12, n, ha="center", va="top", fontsize=7.5, color=INK)
        ax.text(i + 0.46, -0.45, c, ha="center", va="top", fontsize=7, color=MUTED)
    ax.set(xlim=(0, len(items)), ylim=(-0.7, 1)); ax.axis("off")
    ax = axs[1]
    def grey(c):
        r, g, b = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        return (y, y, y)
    for i, (n, c) in enumerate(items[:5]):
        ax.add_patch(plt.Rectangle((i, 0), 0.92, 1, color=grey(c)))
    ax.text(5.1, 0.5, "same colors in grayscale", fontsize=7.5, color=MUTED, va="center")
    ax.set(xlim=(0, len(items)), ylim=(0, 1)); ax.axis("off")
    fig.savefig(Path(__file__).resolve().parent / "palette_swatch.png", dpi=200, facecolor="white", bbox_inches="tight")
