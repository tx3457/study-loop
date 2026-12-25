import { lazy } from 'react'
import { Routes, Route, Navigate } from 'react-router-dom'
import Layout from './components/Layout'
import Today from './pages/Today'
import DailyPlan from './components/DailyPlan'
import Practice from './pages/Practice'
import Documents from './pages/Documents'
import LearningPath from './pages/LearningPath'
import Quiz from './pages/Quiz'
import Autonomous from './pages/Autonomous'
import Adaptive from './pages/Adaptive'

const Courses = lazy(() => import('./pages/Courses'))
const Dashboard = lazy(() => import('./pages/Dashboard'))
const Tutor = lazy(() => import('./pages/Tutor'))
const Notes = lazy(() => import('./pages/Notes'))
const KnowledgeBases = lazy(() => import('./pages/KnowledgeBases'))

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/courses" element={<Courses />} />
        <Route path="/tutor" element={<Tutor />} />
        <Route path="/notes" element={<Notes />} />
        <Route path="/today" element={<Today DailyPlan={DailyPlan} />} />
        <Route path="/practice" element={<Practice />} />
        <Route path="/documents" element={<Documents />} />
        <Route path="/learning-path" element={<LearningPath />} />
        <Route path="/quiz" element={<Quiz />} />
        <Route path="/autonomous" element={<Autonomous />} />
        <Route path="/knowledge-bases/:knowledgeBaseId?" element={<KnowledgeBases />} />
        <Route path="/adaptive" element={<Adaptive />} />
        <Route path="/dashboard" element={<Dashboard />} />
        <Route path="*" element={<Navigate to="/today" replace />} />
      </Route>
    </Routes>
  )
}
