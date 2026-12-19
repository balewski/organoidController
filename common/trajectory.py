"""Compact trajectory plots for the recorded demos."""

import numpy as np


def draw_trajectory(draw, font, title_font, origin, times, x, y, *,
                    x_label, y_label, x_limit, y_limit, second_x=None, second_y=None,
                    title='Trajectory'):
    """Plot synchronized samples with symmetric axes and a one-second highlight."""
    px, py = origin
    background = (17, 23, 33)
    text, ticks, marker = (225, 233, 245), (165, 182, 202), (255, 195, 75)
    draw.rounded_rectangle((px, py, px + 263, py + 352), radius=7, fill=background)
    draw.text((px + 16, py + 12), title, font=title_font, fill=text)
    draw.text((px + 16, py + 44), y_label, font=font, fill=ticks)

    cx, cy, radius = px + 151, py + 168, 94
    left, right = cx - radius, cx + radius
    top, bottom = cy - radius, cy + radius
    for fraction in (-1, -.5, 0, .5, 1):
        u, v = cx + fraction * radius, cy - fraction * radius
        color = (91, 109, 131) if fraction == 0 else (45, 57, 72)
        draw.line((u, top, u, bottom), fill=color)
        draw.line((left, v, right, v), fill=color)
        if fraction in (-1, 0, 1):
            draw.text((left - 6, v), f'{fraction * y_limit:.3g}',
                      anchor='rm', font=font, fill=ticks)
            draw.text((u, bottom + 9), f'{fraction * x_limit:.3g}',
                      anchor='mt', font=font, fill=ticks)
    draw.text((cx, bottom + 30), x_label, anchor='mt', font=font, fill=text)

    traces = [(x, y, (66, 103, 124), (65, 215, 180), 'Last 1 s')]
    if second_x is not None:
        # Both links share cart force, but each has its own angular velocity.
        traces = [(x, y, (43, 125, 114), (70, 220, 190), 'Lower'),
                  (second_x, y if second_y is None else second_y,
                   (108, 86, 159), (175, 135, 255), 'Upper')]

    # Reproject the full history whenever an axis expands.
    endpoints = []
    for i, (xs, ys, history, recent, label) in enumerate(traces):
        lx, ly = px + 16 + i * 88, py + 330
        draw.line((lx, ly, lx + 22, ly), fill=recent, width=2)
        draw.text((lx + 29, ly), label, anchor='lm', font=font, fill=text)
        valid = np.isfinite(xs) & np.isfinite(ys)
        points = list(zip(cx + radius * xs[valid] / x_limit,
                          cy - radius * ys[valid] / y_limit))
        if not points:
            continue
        start = np.searchsorted(times[valid], times[-1] - 1.)
        draw.line(points[:start + 1], fill=history)
        draw.line(points[start:], fill=recent, width=2)
        endpoints.append(points[-1])
    for u, v in endpoints:
        draw.ellipse((u - 5, v - 5, u + 5, v + 5), fill=marker, outline=background)
    lx = px + (192 if second_x is not None else 157)
    draw.ellipse((lx - 4, py + 326, lx + 4, py + 334), fill=marker)
    draw.text((lx + 12, py + 330), 'Now', anchor='lm', font=font, fill=text)
