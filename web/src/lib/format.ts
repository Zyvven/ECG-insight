/**
 * Scores keep their raw values for all comparisons. Only the displayed text
 * gains precision when a score and a threshold would otherwise round to the
 * same two-decimal string.
 */
export function formatScore(score: number, thresholds: number | number[] = []): string {
  const candidates = Array.isArray(thresholds) ? thresholds : [thresholds]
  const collides = (digits: number) =>
    candidates.some(
      (threshold) =>
        threshold !== score && score.toFixed(digits) === threshold.toFixed(digits),
    )

  if (!collides(2)) return score.toFixed(2)
  for (let digits = 3; digits <= 8; digits += 1) {
    if (!collides(digits)) return score.toFixed(digits)
  }
  return score.toString()
}
