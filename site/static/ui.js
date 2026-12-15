// All links and articles work without JavaScript. Filters are shareable through the URL.
(() => {
  const one = selector => document.querySelector(selector)
  const many = selector => Array.from(document.querySelectorAll(selector))
  const input = one('#query')
  if (!input) return
  const cards = one('#cards')
  const filters = many('.runfilters select')
  const categories = many('[data-cat]')
  const views = many('[data-view]')
  const offline = document.body.hasAttribute('data-offline')
  const route = offline ? new URL(location.hash.slice(1) || '/', 'https://offline.invalid') : location
  const params = new URLSearchParams(route.search)
  const items = many(cards ? '.card' : '#records tbody tr')
  const index = items.map(row => (row.textContent + ' ' + (row.dataset.terms || '')).toLowerCase().replace(/\s+/g, ' '))
  const size = 20
  let category = categories.find(btn => btn.dataset.cat === params.get('category'))?.dataset.cat || ''
  let view = params.get('view') === 'list' ? 'list' : 'grid'
  let page = Math.max(1, parseInt(params.get('page'), 10) || 1)

  input.value = params.get('q') || ''
  for (const el of filters) {
    const v = params.get(el.id)
    if (Array.from(el.options).some(option => option.value === v)) el.value = v
    el.addEventListener('change', () => refresh())
  }

  function refresh(keepPage = false) {
    if (!keepPage) page = 1
    const term = input.value.toLowerCase().trim()
    const matches = items.filter((row, i) =>
      (!category || row.dataset.kind === category) &&
      filters.every(el => !el.value || row.dataset[el.id] === el.value) &&
      (cards && /^(p([1-9]|10)|a[12])$/.test(term) ? row.dataset.family.toLowerCase() === term : index[i].includes(term)))
    const count = matches.length
    const pages = Math.ceil(count / size)
    page = Math.min(page, Math.max(1, pages))
    const visible = new Set(cards ? matches : matches.slice((page - 1) * size, page * size))
    for (const row of items) row.hidden = !visible.has(row)
    one('#count').textContent = count + (cards ? ' experiment' : ' run') + (count === 1 ? '' : 's')
    one('#empty').hidden = count !== 0
    if (cards) {
      cards.classList.toggle('list', view === 'list')
      for (const btn of categories) btn.setAttribute('aria-pressed', btn.dataset.cat === category)
      for (const btn of views) btn.setAttribute('aria-pressed', btn.dataset.view === view)
    } else {
      one('#records').hidden = !count
      one('.paging').hidden = pages <= 1
      one('#prev').disabled = page <= 1
      one('#next').disabled = page >= pages
      one('#position').textContent = page + ' / ' + pages
    }
    const query = new URLSearchParams()
    if (term) query.set('q', input.value)
    if (category) query.set('category', category)
    if (view === 'list') query.set('view', view)
    if (page > 1) query.set('page', page)
    for (const el of filters) if (el.value) query.set(el.id, el.value)
    const updated = route.pathname + (query.size ? '?' + query : '') + route.hash
    const current = offline ? location.hash.slice(1) : location.pathname + location.search + location.hash
    if (updated !== current) history.replaceState(null, '', (offline ? '#' : '') + updated)
  }

  for (const btn of categories) btn.addEventListener('click', () => {
    category = btn.dataset.cat
    refresh()
  })
  for (const btn of views) btn.addEventListener('click', () => {
    view = btn.dataset.view
    refresh()
  })
  if (!cards) {
    for (const [id, change] of [['#next', 1], ['#prev', -1]]) {
      one(id).addEventListener('click', () => {
        page += change
        refresh(true)
        one('.runfilters').scrollIntoView({block:'start'})
        input.focus({preventScroll:true})
      })
    }
  }
  one('#reset').addEventListener('click', () => {
    category = ''
    input.value = ''
    for (const el of filters) el.value = ''
    refresh()
    input.focus()
  })
  input.addEventListener('input', () => refresh())
  document.onkeydown = event => {
    if (event.key === '/' && !event.ctrlKey && !event.metaKey && !event.altKey && document.activeElement !== input) {
      event.preventDefault()
      input.focus()
    }
    if (event.key === 'Escape' && document.activeElement === input) {
      input.value = ''
      refresh()
      input.blur()
    }
  }
  refresh(true)
})()
