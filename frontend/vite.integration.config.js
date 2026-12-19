import process from 'node:process'
import base from './vite.config.js'

const port = Number(process.env.STUDYLOOP_E2E_API_PORT)
if (!Number.isInteger(port) || port < 1 || port > 65535) {
  throw new Error('The integration runner must provide a local API port')
}

export default {
  ...base,
  envDir: false,
  server: {
    ...base.server,
    proxy: {
      '/api': { ...base.server.proxy['/api'], target: `http://127.0.0.1:${port}` },
    },
  },
}
