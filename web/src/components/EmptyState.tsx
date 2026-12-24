interface EmptyStateProps {
  title: string
  message: string
}

export function EmptyState({ title, message }: EmptyStateProps) {
  return (
    <section className="emptyState" aria-live="polite">
      <h2>{title}</h2>
      <p>{message}</p>
    </section>
  )
}
