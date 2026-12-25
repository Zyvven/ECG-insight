interface StatusPanelProps {
  title: string
  message: string
  hint?: string
  actionLabel?: string
  onAction?: () => void
}

export function StatusPanel({
  title,
  message,
  hint,
  actionLabel,
  onAction,
}: StatusPanelProps) {
  return (
    <section className="emptyState" role="status" aria-live="polite">
      <h2>{title}</h2>
      <p>{message}</p>
      {hint ? <p className="statusHint">{hint}</p> : null}
      {actionLabel && onAction ? (
        <button className="retryButton" type="button" onClick={onAction}>
          {actionLabel}
        </button>
      ) : null}
    </section>
  )
}
