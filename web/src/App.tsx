import { useEffect, useState } from 'react'
import { Footer } from './components/Footer'
import { TopBar } from './components/TopBar'
import { demoData } from './data'
import { ResultsPage } from './pages/ResultsPage'
import { SamplePage } from './pages/SamplePage'
import type { Page } from './types'

export default function App() {
  const [page, setPage] = useState<Page>('sample')
  const { records, labels, thresholds } = demoData

  useEffect(() => {
    window.scrollTo(0, 0)
  }, [page])

  return (
    <>
      <TopBar page={page} onNavigate={setPage} />
      <main>
        {page === 'sample' ? (
          <SamplePage
            records={records}
            labels={labels}
            fixedThresholds={thresholds.fixed}
            exampleThresholds={thresholds.example}
          />
        ) : (
          <ResultsPage
            records={records}
            fixedThresholds={thresholds.fixed}
            exampleThresholds={thresholds.example}
          />
        )}
      </main>
      <Footer />
    </>
  )
}
