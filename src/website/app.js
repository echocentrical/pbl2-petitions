const official = 'https://petition.parliament.uk';
const storageKey = 'petition-research-v1';
const main = document.querySelector('main');
const menu = document.querySelector('#menu-toggle');

const freshSession = () => ({
  draft: { location: 'GB' },
  furthest: 0,
  phase: '',
  supporters: 0,
});
let session = freshSession();
try {
  session = JSON.parse(sessionStorage.getItem(storageKey)) || session;
} catch {
  // The demo can run without session storage.
}

function save() {
  try {
    sessionStorage.setItem(storageKey, JSON.stringify(session));
  } catch {
    // Keep the current run working in memory.
  }
}

let petitions = [];
let catalogState = 'loading';
fetch('petitions.json')
  .then(response => {
    if (!response.ok) throw new Error('Petition listing unavailable');
    return response.json();
  })
  .then(rows => {
    petitions = rows;
    catalogState = 'ready';
  })
  .catch(() => { catalogState = 'unavailable'; })
  .finally(() => {
    if (['home', 'browse'].includes(route().page)) render(false);
  });

const creationSteps = ['eligibility', 'title', 'similar', 'summary', 'details', 'creator', 'review'];
const phasePages = {
  submitted: 'submitted',
  gathering: 'supporters',
  moderation: 'moderation',
  published: 'published',
  rejected: 'rejected',
};
const example = {
  eligibility: 'yes',
  title: 'Fund more shaded seating at bus stops across England',
  summary: 'Create a national fund that helps local transport authorities install covered seating at bus stops in England.',
  details: 'Covered seating would make waiting for buses easier in hot and wet weather, especially for older residents and people who have difficulty standing.',
  name: 'Alex Taylor',
  email: 'alex.taylor@example.test',
  emailAgain: 'alex.taylor@example.test',
  location: 'GB',
  postcode: 'SW1A 1AA',
  updates: true,
};
const textFields = {
  title: {
    label: 'Petition title',
    hint: 'Give your petition a short title that states what you want the UK Government or Parliament to do.',
    rows: 2,
    limit: 80,
    required: true,
  },
  summary: {
    label: 'Say what you want the UK Government or Parliament to do',
    hint: 'Summarise the change you’re asking for. Be specific about the action you want taken.',
    rows: 5,
    limit: 300,
    required: true,
  },
  details: {
    label: 'Add more information to your petition',
    hint: 'Explain why the action matters and give people enough context to understand the issue. This section is optional.',
    rows: 7,
    limit: 500,
    required: false,
  },
};
const numbers = new Intl.NumberFormat('en-GB');
const dates = new Intl.DateTimeFormat('en-GB', { dateStyle: 'long' });
const countryNames = new Intl.DisplayNames(['en-GB'], { type: 'region' });
const countries = (`AF AL DZ AS AD AO AI AQ AG AR AM AW AU AT AZ BS BH BD BB BY BE BZ BJ BM BT BO BQ BA BW BV BR IO BN BG BF BI CV KH CM CA KY CF TD CL CN CX CC CO KM CG CD CK CR CI HR CU CW CY CZ DK DJ DM DO EC EG SV GQ ER EE SZ ET FK FO FJ FI FR GF PF TF GA GM GE DE GH GI GR GL GD GP GU GT GG GN GW GY HT HM VA HN HK HU IS IN ID IR IQ IE IM IL IT JM JP JE JO KZ KE KI KP KR XK KW KG LA LV LB LS LR LY LI LT LU MO MG MW MY MV ML MT MH MQ MR MU YT MX FM MD MC MN ME MS MA MZ MM NA NR NP NL NC NZ NI NE NG NU NF MP NO OM PK PW PS PA PG PY PE PH PN PL PT PR QA RE RO RU RW BL SH KN LC MF PM VC WS SM ST SA SN RS SC SL SG SX SK SI SB SO ZA GS SS ES LK SD SR SJ SE CH SY TW TJ TZ TH TL TG TK TO TT TN TR TM TC TV UG UA AE US UM UY UZ VU VE VN VG VI WF EH YE ZM ZW`).split(' ');
countries.sort((left, right) => countryNames.of(left).localeCompare(countryNames.of(right), 'en-GB'));

function escape(value = '') {
  return String(value).replace(/[&<>"']/g, symbol => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[symbol]);
}

function route() {
  const [page = '', query = ''] = location.hash.slice(1).split('?');
  return { page: page || 'start', params: new URLSearchParams(query) };
}

function go(page, replace = false) {
  const hash = '#' + page;
  if (location.hash === hash) {
    render();
  } else if (replace) {
    history.replaceState(null, '', hash);
    render();
  } else {
    location.hash = page;
  }
}

function button(label, action, kind = 'button') {
  return `<button type="button" class="${kind}" data-action="${action}">${label}</button>`;
}
function linkButton(label, page) {
  return `<a class="button" href="#${page}">${label}</a>`;
}
function submit(label = 'Continue') {
  return `<div class="button-group"><button type="submit" class="button">${label}</button></div>`;
}
function back(page) {
  return `<a class="button-back" href="#${page}">Back</a>`;
}
function heading(title, eyebrow = 'Start a petition') {
  return `<h1 tabindex="-1">${eyebrow ? `<span class="heading-secondary">${eyebrow}</span>` : ''}${title}</h1>`;
}
function layout(content, aside = '') {
  return `<div class="container"><div class="grid-row margin-top-7">
    <div class="grid-column-two-thirds-from-laptop">${content}</div>${aside}
  </div></div>`;
}
function box(title, content) {
  return `<section class="research-panel" aria-label="${title}"><h2 class="heading-3">${title}</h2>${content}</section>`;
}

function startPage() {
  const target = phasePages[session.phase] || creationSteps[session.furthest];
  return layout(`
    ${heading('Start a petition', '')}
    <p class="lede">Petitions are a way to ask the UK Government or Parliament to take action on an issue you care about. Read <a href="#guidance">the guidance</a> to find out what you’ll need to create and submit your petition.</p>
    <h2>How it works</h2>
    <ul class="bulleted-list">
      <li>Write a clear and specific petition action</li>
      <li>Provide details about what you want to happen and why</li>
      <li>Check that your petition <a href="#standards">meets the petition standards</a></li>
    </ul>
    <p>After you’ve submitted your petition, you’ll need to share it with at least five supporters before it can be reviewed.</p>
    <div class="button-group start-actions">
      ${linkButton(session.phase || session.furthest ? 'Continue your walkthrough' : 'Start your petition', target)}
      ${session.phase || session.furthest ? button('Reset walkthrough', 'reset', 'button-link') : button('Try an example petition', 'example', 'button-link')}
    </div>
  `, `<aside class="grid-column-one-third-from-laptop display-none display-from-laptop">
    <nav class="sticky-menu" aria-label="Other information">
      <h3>Other information</h3>
      <ul><li><a href="#guidance">How petitions work</a></li>
        <li><a href="#standards">Petition standards</a></li>
        <li><a href="#privacy">Prototype privacy</a></li></ul>
    </nav></aside>`);
}

function searchForm(query = '') {
  return `<form class="search-row" data-form="search" role="search">
    <div class="form-group">
      <label for="search" class="visually-hidden">Search petitions</label>
      <input id="search" type="search" name="query" value="${escape(query)}" placeholder="Search petitions" maxlength="160">
    </div><button class="button" type="submit">Search</button>
  </form>`;
}

function resultList(rows, showBackground = false) {
  return `<ul class="research-results">${rows.map(([id, title, summary, count]) => `
    <li><h2 class="heading-3"><a href="${official}/petitions/${id}" target="_blank" rel="noopener">${escape(title)}<span class="visually-hidden"> (opens in a new tab)</span></a></h2>
    ${showBackground && summary ? `<p>${escape(summary)}</p>` : ''}
    <p>${numbers.format(count)} signatures</p></li>`).join('')}</ul>`;
}

function homePage() {
  return `<header id="hero-banner"><div class="container">
    ${heading('Find, sign and create petitions', '')}${searchForm()}
  </div></header>
  <div class="container">
    <section class="hero-card">
      <h2>Start a petition</h2>
      <p>British citizens and UK residents can create petitions.</p>
      <div class="button-group">${linkButton('Start a petition', 'start')}</div>
    </section>
    <hr>
    <section class="petition-items"><h2>Open petitions</h2>
      ${petitions.length ? resultList(petitions.slice(0, 3)) : ''}
      <p><a href="#browse">Browse open petitions</a></p>
    </section>
  </div>`;
}

// The prototype server (website/server.py) compares the title with open petitions by embedding distance.
let similarCheck = { title: null, state: 'idle', rows: [] };
function checkSimilar(title) {
  similarCheck = { title, state: 'loading', rows: [] };
  fetch('api/similar', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title }),
  })
    .then(response => {
      if (!response.ok) throw new Error('Similar-petition check unavailable');
      return response.json();
    })
    .then(result => {
      if (similarCheck.title === title) similarCheck = { title, state: 'ready', rows: result.petitions };
    })
    .catch(() => {
      if (similarCheck.title === title) similarCheck = { title, state: 'unavailable', rows: [] };
    })
    .finally(() => {
      if (route().page === 'similar' && similarCheck.title === title) render(false);
    });
}

function browsePage(params) {
  const query = (params.get('query') || '').slice(0, 160).trim();
  const rows = query ? petitions.filter(row => row[1].toLowerCase().includes(query.toLowerCase())) : petitions;
  const pageSize = 20;
  const last = Math.max(1, Math.ceil(rows.length / pageSize));
  const current = Math.max(1, Math.min(last, Number.parseInt(params.get('page'), 10) || 1));
  const address = page => '#browse?' + new URLSearchParams({ query, page });
  let results = '<p aria-live="polite">Loading open petitions…</p>';
  if (catalogState === 'unavailable') results = '<p>The petition list is unavailable.</p>';
  if (catalogState === 'ready') {
    results = rows.length
      ? `<p>${numbers.format(rows.length)} ${rows.length === 1 ? 'petition' : 'petitions'}</p>
        ${resultList(rows.slice((current - 1) * pageSize, current * pageSize))}
        <nav aria-label="Results pages"><p>
          ${current > 1 ? `<a href="${escape(address(current - 1))}">Previous</a> · ` : ''}
          Page ${current} of ${last}
          ${current < last ? ` · <a href="${escape(address(current + 1))}">Next</a>` : ''}
        </p></nav>`
      : '<p>No petition titles matched your search.</p>';
  }
  return layout(`${heading('Browse petitions', '')}
    <p>Search the open petitions, refreshed from the UK Parliament petitions site daily.</p>${searchForm(query)}${results}`);
}

function eligibilityPage(supporter = false) {
  const key = supporter ? 'supportEligibility' : 'eligibility';
  const selected = supporter ? session[key] : session.draft[key];
  return layout(`
    ${supporter ? back('supporters') : ''}
    <form data-form="${key}" novalidate>
      <fieldset>
        <legend>${heading('Are you a British citizen or UK resident?', supporter ? 'Support this petition' : 'Start a petition')}</legend>
        <div class="form-group">
          <p id="eligibility-hint" class="form-hint">Only British citizens or UK residents can ${supporter ? 'support' : 'create'} petitions.</p>
          ${['yes', 'no'].map(choice => `<div class="multiple-choice">
            <input id="${key}-${choice}" name="${key}" value="${choice}" type="radio" aria-describedby="eligibility-hint" ${selected === choice ? 'checked' : ''}>
            <label for="${key}-${choice}">${choice === 'yes' ? 'Yes' : 'No'}</label>
          </div>`).join('')}
        </div>
      </fieldset>
      ${submit()}
    </form>`);
}

function textareaPage(page, editing) {
  const field = textFields[page];
  const prior = { title: 'eligibility', summary: 'similar', details: 'summary' }[page];
  const value = session.draft[page] || '';
  return layout(`
    ${back(editing ? 'review' : prior)}
    <form data-form="${page}" data-editing="${editing}" novalidate>
      ${heading(`<label for="${page}">${field.label}</label>`)}
      <div class="form-group">
        <p id="${page}-hint" class="form-hint">${field.hint}</p>
        ${page === 'summary' ? '<p class="form-hint"><a href="#standards">Read the petition standards</a>.</p>' : ''}
        <textarea name="${page}" id="${page}" rows="${field.rows}" aria-describedby="${page}-hint character-count" data-limit="${field.limit}" ${field.required ? 'required' : ''}>${escape(value)}</textarea>
        <div id="character-count" class="character-count" aria-live="polite">${countLabel(value, field.limit)}</div>
        ${page === 'title' ? '<div class="panel-indent"><p>Focus your petition on one action that the UK Government or Parliament can take.</p></div>' : ''}
      </div>
      ${submit(editing && page !== 'title' ? 'Save changes' : 'Continue')}
    </form>`);
}

function countLabel(value, limit) {
  const remaining = limit - [...value.trim()].length;
  if (!value) return limit + ' characters max';
  return Math.abs(remaining) + (Math.abs(remaining) === 1 ? ' character ' : ' characters ') + (remaining < 0 ? 'over the limit' : 'remaining');
}

function similarPage(editing) {
  const title = session.draft.title || '';
  if (similarCheck.title !== title) checkSimilar(title);
  const { state, rows } = similarCheck;
  let content = `${heading('We checked for similar petitions')}
    <p>We checked for similar petitions and it doesn’t look like there are any.</p>
    <p>But there might be a similar petition that has used different words. If there is already a petition on the same topic, your petition might not be published.</p>`;
  if (state === 'loading') {
    content = `${heading('Checking for similar petitions')}<p role="status">Checking for similar petitions…</p>`;
  } else if (state === 'unavailable') {
    content = `${heading('We couldn’t check for similar petitions')}
      <p>The similar-petition check needs the prototype server and a local Ollama model. You can continue with your petition.</p>`;
  } else if (rows.length) {
    content = `${heading('We found similar petitions to yours')}
      <p>Sign and share one of the petitions below instead of creating a new one.</p>
      <p>If there is already another petition on the same topic, your petition is likely to be rejected.</p>
      <div class="panel-indent"><p>If you think your petition is different, continue creating your petition</p></div>
      <hr>
      ${rows.map(([id, action, background, count]) => `<div class="petition-item-existing">
        <h2 class="heading-3"><a href="${official}/petitions/${id}" target="_blank" rel="noopener">${escape(action)}<span class="visually-hidden"> (opens in a new tab)</span></a></h2>
        <p>${escape(background)}</p>
        <p><strong>Total signatures</strong> ${numbers.format(count)}</p>
        <hr>
      </div>`).join('')}`;
  }
  return layout(`${back('title' + (editing ? '?edit=1' : ''))}
    ${content}<p class="research-note">Open petitions from the UK Parliament petitions site, refreshed daily</p>
    <div class="button-group">${button('Continue with my petition', editing ? 'back-to-review' : 'continue-after-similar')}</div>`);
}

function inputField(name, label, hint, value = '', type = 'text') {
  return `<div class="form-group">
    <label for="${name}">${label}</label>
    <span id="${name}-hint" class="form-hint">${hint}</span>
    <input id="${name}" name="${name}" type="${type}" value="${escape(value)}" aria-describedby="${name}-hint" maxlength="${name === 'postcode' ? 10 : 255}" ${name === 'postcode' ? 'class="half-width"' : ''} autocomplete="off" required>
  </div>`;
}

function contactFields(details, creator = true) {
  const locationCode = details.location || 'GB';
  return `
    ${inputField('name', 'Full name', 'Use an invented full name for this research session.', details.name)}
    ${inputField('email', 'Email address', 'Use a sample address such as alex.taylor@example.test.', details.email, 'email')}
    ${inputField('emailAgain', 'Confirm email address', 'Enter the same address again.', details.emailAgain, 'email')}
    <div class="form-group">
      <label for="location">Location</label>
      <select id="location" name="location" required>
        ${['GB', ...countries].map(code => `<option value="${code}" ${locationCode === code ? 'selected' : ''}>${escape(countryNames.of(code))}</option>`).join('')}
      </select>
    </div>
    <div id="postcode-row" ${locationCode === 'GB' ? '' : 'hidden'}>
      ${inputField('postcode', 'Postcode', 'Your postcode identifies your constituency on the live service. Try SW1A 1AA here.', details.postcode)}
    </div>
    ${creator ? `<div class="form-group"><div class="multiple-choice">
      <input id="updates" type="checkbox" name="updates" ${details.updates ? 'checked' : ''}>
      <label for="updates">I want to receive email updates about this petition</label>
    </div></div>` : ''}`;
}

function contactPage(editing, supporter = false) {
  const details = supporter ? session.supportDraft || {} : session.draft;
  return layout(`${back(supporter ? 'support-sign' : editing ? 'review' : 'details')}
    ${heading('Confirm your details', supporter ? 'Support this petition' : 'Start a petition')}
    <p>Enter sample contact details to see what the form asks for.</p>
    <form data-form="${supporter ? 'support-contact' : 'creator'}" data-editing="${editing}" novalidate autocomplete="off">
      ${contactFields(details, !supporter)}
      <div class="panel-indent"><p>The research prototype keeps these details in this browser tab. It simulates emails and signatures.</p></div>
      ${submit(editing ? 'Save changes' : 'Continue')}
    </form>
    <p class="research-note">${button('Fill with sample details', supporter ? 'sample-supporter' : 'sample-creator', 'button-link')}</p>`);
}

function summaryCard(title, rows) {
  return `<section class="summary-card">
    <div class="summary-card__title-wrapper"><h2 class="summary-card__title">${title}</h2></div>
    <div class="summary-card__content"><dl class="summary-list">
      ${rows.map(([label, value, edit]) => `<div class="summary-list__row">
        <dt class="summary-list__key">${label}</dt>
        <dd class="summary-list__value text-preserve">${escape(value || '–')}</dd>
        ${edit ? `<dd class="summary-list__actions"><a href="#${edit}">Change<span class="visually-hidden"> ${label.toLowerCase()}</span></a></dd>` : ''}
      </div>`).join('')}
    </dl></div></section>`;
}
function contactRows(details, edit, creator = true) {
  const rows = [['Full name', details.name, edit], ['Email address', details.email, edit],
    ['Location', countryNames.of(details.location || 'GB'), edit]];
  if (details.location === 'GB') rows.push(['Postcode', details.postcode, edit]);
  if (creator) rows.push(['Email updates', details.updates ? 'Yes' : 'No', edit]);
  return rows;
}
// "Get advice" sends the draft to the prototype server, which adds a unique id and sends both over TCP to the
// scheduler ([scheduler] in app.config). The scheduler runs duplication and classification, then generation,
// and replies with the recommendation text and the duplication checker's five most similar open petitions.
let adviceCheck = { key: null, state: 'idle', result: null };
function draftKey() {
  const { title, summary, details = '' } = session.draft;
  return JSON.stringify([title, summary, details]);
}
function requestAdvice() {
  const key = draftKey();
  const [title, summary, details] = JSON.parse(key);
  adviceCheck = { key, state: 'loading', result: null };
  render(false);
  document.querySelector('#advice-heading')?.focus();
  fetch('api/advice', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title, summary, details }),
  })
    .then(response => {
      if (!response.ok) throw new Error('Advice unavailable');
      return response.json();
    })
    .then(result => {
      if (adviceCheck.key === key) adviceCheck = { key, state: 'ready', result };
    })
    .catch(() => {
      if (adviceCheck.key === key) adviceCheck = { key, state: 'unavailable', result: null };
    })
    .finally(() => {
      if (route().page === 'review' && adviceCheck.key === key) {
        render(false);
        document.querySelector('#advice-heading')?.focus();
      }
    });
}
// The similarity bar spans cosine 0.7 to 1; the line marks the duplicate-flag threshold.
const barPosition = value => Math.max(0, Math.min(100, (value - 0.7) / 0.3 * 100));
function duplicateRows({ threshold, petitions }) {
  if (!petitions.length) return '<p>No open petitions are similar to yours.</p>';
  return `<ol class="match-list">${petitions.map((row, index) => `<li class="match">
      <span class="match-rank" aria-hidden="true">${index + 1}</span>
      <div class="match-body">
        <a href="${official}/petitions/${Number(row.petition_id)}" target="_blank" rel="noopener">${escape(row.action)}</a>
        ${row.likely_duplicate ? '<strong class="match-flag">Likely duplicate</strong>' : ''}
        <span class="match-meta">${numbers.format(row.signatures)} signatures · similarity ${row.cosine.toFixed(3)}</span>
        <span class="match-bar" aria-hidden="true"><i class="${row.likely_duplicate ? 'flagged' : ''}" style="width:${barPosition(row.cosine)}%"></i><u style="left:${barPosition(threshold)}%"></u></span>
      </div></li>`).join('')}</ol>
    <p class="research-note">The bar shows how close each petition’s text is in meaning to yours (cosine similarity). Petitions at or past the line (${threshold.toFixed(2)}) are flagged as likely duplicates. Links open the petition on the official site.</p>`;
}
// One entry per problem found. The note says whether the model wrote the text for this draft or it is fixed wording.
function suggestionRows(suggestions) {
  return `<ul class="suggestion-list">${suggestions.map(row => `<li class="suggestion">
      <strong>${escape(row.rule)}</strong>
      <span>${escape(row.text)}</span>
      <span class="match-meta">${row.generated ? 'Written for your draft by the model' : 'Standard wording for this rule'}</span></li>`).join('')}</ul>
    <p class="research-note">These are only suggestions, and the check can be wrong. You know your petition best.</p>`;
}
function violationSummary(violations, suggestions) {
  const shown = new Set(suggestions.map(row => row.label));
  const others = violations.filter(row => !shown.has(row.label));
  return others.length ? `<p>Also possibly: ${others.map(row => escape(row.rule.toLowerCase())).join('; ')}.</p>` : '';
}
function adviceResult({ id, text, violations, suggestions, duplicates }) {
  return `<h3 class="heading-4">Similar open petitions</h3>
    ${duplicates ? duplicateRows(duplicates) : '<p>The duplicate check was unavailable, so similar petitions aren’t shown.</p>'}
    <h3 class="heading-4">Advice</h3>
    ${suggestions?.length ? suggestionRows(suggestions) + violationSummary(violations, suggestions)
      : `<p class="text-preserve">${escape(text)}</p>`}
    <p class="research-note">Request ${escape(id.slice(0, 12))}…</p>
    <div class="button-group">${button('Get advice again', 'get-advice')}</div>`;
}
function advicePanel() {
  const check = adviceCheck.key === draftKey() ? adviceCheck : { state: 'idle' };
  const body = {
    idle: () => `<p>Get suggestions on how to make your petition clearer and more likely to meet the petition standards, and see the open petitions most like yours.</p>
      <div class="button-group">${button('Get advice', 'get-advice')}</div>`,
    loading: () => '<p role="status">Checking your petition and writing advice. This can take a minute.</p>',
    unavailable: () => `<p role="status">We couldn’t get advice. It needs the scheduler, the duplication checker, the classifier and the generator running.</p>
      <div class="button-group">${button('Try again', 'get-advice')}</div>`,
    ready: () => adviceResult(check.result),
  }[check.state]();
  return `<aside class="grid-column-one-third-from-laptop">
    <section class="research-panel advice-panel" aria-labelledby="advice-heading">
      <h2 class="heading-3" id="advice-heading" tabindex="-1">Advice on your petition</h2>${body}
    </section></aside>`;
}

function reviewPage() {
  const draft = session.draft;
  // The intro sits in its own row so the advice panel's top lines up with the first summary card.
  return `<div class="container"><div class="grid-row margin-top-7">
    <div class="grid-column-two-thirds-from-laptop">${back('creator')}${heading('Check and submit your petition')}
    <p>Review your petition and contact details. Use ‘Change’ to edit an answer before submitting.</p></div>
  </div><div class="grid-row">
    <div class="grid-column-two-thirds-from-laptop">${summaryCard('Your petition', [
      ['Petition title', draft.title, 'title?edit=1'],
      ['What you want the UK Government or Parliament to do', draft.summary, 'summary?edit=1'],
      ['More information about your petition', draft.details, 'details?edit=1'],
    ])}
    ${summaryCard('Your details', contactRows(draft, 'creator?edit=1'))}
    <div class="panel-indent"><p>On the live service, your name is shown on the published petition and you cannot edit the petition after submitting it.</p></div>
    <form data-form="review">${submit('Submit your petition')}</form></div>${advicePanel()}
  </div></div>`;
}

function petitionText() {
  const { title, summary, details } = session.draft;
  return `<h2>${escape(title)}</h2><p class="text-preserve">${escape(summary)}</p>
    ${details ? `<p class="text-preserve">${escape(details)}</p>` : ''}`;
}

function submittedPage() {
  return layout(`${heading('What happens next')}
    <p>You’ve submitted your petition in the walkthrough.</p>
    <h2>Find five supporters for your petition</h2>
    <p>On the live service, you receive an email with a link to send to potential supporters. Five people need to confirm their support before the petition can be reviewed.</p>
    ${box('Research walkthrough', '<p>Open the simulated message to try the next part of the journey.</p>' +
      linkButton('Open sample email', 'email'))}`);
}

function emailPage() {
  return layout(`${back(session.phase === 'submitted' ? 'submitted' : 'supporters')}
    ${heading('Find supporters for your petition', 'Simulated email')}
    <p><strong>To</strong> ${escape(session.draft.email)}</p>
    <p>Share the supporter link with people who might sign your petition.</p>
    <hr>${petitionText()}
    <div class="button-group">${button('Open the supporter link', 'open-support')}</div>`);
}

function supportersPage() {
  const count = session.supporters;
  const remaining = 5 - count;
  return layout(`${heading('This petition is gathering support', '')}
    ${petitionText()}
    <p>${remaining} more ${remaining === 1 ? 'supporter is' : 'supporters are'} needed before the petition can be checked against the <a href="#standards">petition standards</a>.</p>
    ${box('Research walkthrough', `
      <p><strong>${count} of 5 supporters confirmed</strong></p>
      <div class="button-group">
        ${button('Try the supporter signing flow', 'start-support')}
        ${button('Simulate remaining supporters', 'simulate-support', 'button-link')}
      </div>
      <p><a href="#email">View the sample creator email</a></p>`)}`);
}

function supportSignPage() {
  return layout(`${back('supporters')}${heading('Support this petition', '')}
    ${petitionText()}<div class="button-group">${linkButton('Sign this petition', 'support-eligibility')}</div>`);
}

function supportReviewPage() {
  return layout(`${back('support-contact')}${heading('Check your details', 'Support this petition')}
    ${summaryCard('Your details', contactRows(session.supportDraft, 'support-contact', false))}
    <form data-form="support-review">${submit('Sign this petition')}</form>`);
}

function supportConfirmPage() {
  return layout(`${heading('Check your email', 'Support this petition')}
    <p>On the live service, the supporter clicks a link in a confirmation email to make their signature count.</p>
    ${box('Simulated email', `<p><strong>To</strong> ${escape(session.supportDraft.email)}</p>
      ${button('Confirm this signature', 'confirm-support')}`)}`);
}

function moderationPage() {
  return layout(`${heading('We’re checking this petition', '')}
    ${petitionText()}
    <p>Five people have supported this petition. The next step is a review against the <a href="#standards">petition standards</a>.</p>
    ${box('Research walkthrough', `<p>Choose a moderation outcome to see what happens next.</p>
      <div class="button-group">${button('Simulate approval', 'publish')}${button('Simulate rejection', 'reject', 'button-link')}</div>`)}`);
}

function publishedPage() {
  const close = new Date(session.publishedAt);
  const closingDay = close.getDate();
  close.setDate(1);
  close.setMonth(close.getMonth() + 7, 0);
  close.setDate(Math.min(closingDay, close.getDate()));
  return layout(`
    <div class="research-notice"><strong>Demo petition published</strong></div>
    ${heading(escape(session.draft.title), 'Open petition')}
    <p class="text-preserve">${escape(session.draft.summary)}</p>
    ${session.draft.details ? `<details><summary>More details</summary><p class="text-preserve">${escape(session.draft.details)}</p></details>` : ''}
    <div class="button-group">${session.publicSigned ? '' : button('Sign this demo petition', 'public-sign')}</div>
    ${session.publicSigned ? '<p class="prototype-status" role="status" tabindex="-1">Your demo signature has been counted.</p>' : ''}
    <p class="signature-total">${1 + session.supporters + Number(Boolean(session.publicSigned))} signatures</p>
    <p>Created by ${escape(session.draft.name)}<br>Closing date ${dates.format(close)}</p>
    <p class="research-note">${button('Reset walkthrough', 'reset', 'button-link')}</p>`);
}

function rejectedPage() {
  return layout(`${heading('This petition was not accepted', '')}
    ${petitionText()}
    <h2>Example reason</h2>
    <p>The request needs to identify a specific action that the UK Government or Parliament can take. This is a sample decision for the demonstration.</p>
    <p><a href="#standards">Read the petition standards</a></p>
    <div class="button-group">${button('Start a new walkthrough', 'reset')}</div>`);
}

const information = {
  guidance: ['How petitions work', `
    <p>British citizens and UK residents can create an e-petition asking the UK Government or Parliament to take a specific action.</p>
    <h2>From a draft to an open petition</h2>
    <ol>
      <li>Write your request, check for similar petitions and review your details.</li>
      <li>Submit the petition and find five eligible supporters.</li>
      <li>The Petitions Team reviews the petition and publishes it if it meets the standards.</li>
    </ol>
    <p>Published petitions normally remain open for six months. A petition with 10,000 signatures receives a government response. At 100,000 it is considered for debate.</p>
    <p><a href="${official}/help">Read the official guidance</a></p>`],
  standards: ['Petition standards', `
    <p>State the action clearly and check that the UK Government or House of Commons has responsibility for it.</p>
    <ul class="bulleted-list">
      <li>Look for an open petition that already asks for the same action.</li>
      <li>Keep the request within national responsibilities and check whether the action is already happening.</li>
      <li>Remove private or confidential information, personal accusations and references to active court proceedings.</li>
    </ul>
    <p><a href="${official}/standards">Read the full official standards</a></p>`],
  privacy: ['Prototype privacy', `
    <p>Use invented names and email addresses. This demo stores your progress and sample details in this tab’s session storage. The demo simulates submission, signing, email and moderation in your browser.</p>
    <p>Reset the walkthrough or close the tab to clear the session.</p>
    <p><a href="${official}/privacy">Read the official service’s privacy notice</a></p>`],
  sources: ['Sources and credits', `
    <p>The petition creation steps and form styling are adapted from the open-source UK e-petitions service. This version uses a research wordmark and Source Sans 3.</p>
    <ul class="bulleted-list">
      <li><a href="https://github.com/alphagov/e-petitions/tree/c0f5ec6">Official source code</a> · <a href="UPSTREAM-LICENCE.txt">MIT licence</a></li>
      <li><a href="assets/source-sans-3-OFL.txt">Source Sans 3 font licence</a></li>
      <li>Open petitions from the UK Parliament petitions site, refreshed daily · <a href="https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/">Open Government Licence v3.0</a></li>
    </ul>
    <p>The similar-petition check works like the official one: it compares the meaning of your title with open petitions using text embeddings and lists up to five of the closest. The prototype uses a local nomic-embed-text model and the open petitions from the petitions site, refreshed daily. The official service uses its own embedding model and current petition listings.</p>`],
};

function render(moveFocus = true) {
  const { page, params } = route();
  const phase = session.phase;
  const step = creationSteps.indexOf(page);
  const editing = params.has('edit') && session.furthest === creationSteps.length - 1;
  const currentPhasePage = phasePages[phase];
  if (step >= 0 && phase) return go(currentPhasePage, true);
  if (step > session.furthest) return go(creationSteps[session.furthest], true);
  if (Object.values(phasePages).includes(page) && currentPhasePage !== page) {
    return go(currentPhasePage || 'start', true);
  }
  if (page === 'email' && !['submitted', 'gathering'].includes(phase)) {
    return go(currentPhasePage || 'start', true);
  }
  if (page.startsWith('support-') && phase !== 'gathering') return go(currentPhasePage || 'start', true);
  if (page === 'support-contact' && session.supportEligibility !== 'yes') return go('support-eligibility', true);
  if (page === 'support-review' && !session.supportDraft?.email) return go('support-contact', true);
  if (page === 'support-confirm' && !session.pendingSupport) return go('supporters', true);

  const screens = {
    start: startPage,
    home: homePage,
    browse: () => browsePage(params),
    eligibility: eligibilityPage,
    ineligible: () => layout(`${back('eligibility')}${heading('You can’t create a petition')}
      <p>British citizens and UK residents can create petitions.</p><p><a href="#start">Return to the start page</a></p>`),
    title: () => textareaPage('title', editing),
    similar: () => similarPage(editing),
    summary: () => textareaPage('summary', editing),
    details: () => textareaPage('details', editing),
    creator: () => contactPage(editing),
    review: reviewPage,
    submitted: submittedPage,
    email: emailPage,
    supporters: supportersPage,
    'support-sign': supportSignPage,
    'support-eligibility': () => eligibilityPage(true),
    'support-ineligible': () => layout(`${back('support-eligibility')}${heading('You can’t support this petition', '')}
      <p>British citizens and UK residents can support petitions.</p><p><a href="#supporters">Return to the walkthrough</a></p>`),
    'support-contact': () => contactPage(false, true),
    'support-review': supportReviewPage,
    'support-confirm': supportConfirmPage,
    moderation: moderationPage,
    published: publishedPage,
    rejected: rejectedPage,
  };
  const info = Object.hasOwn(information, page) ? information[page] : null;
  main.innerHTML = Object.hasOwn(screens, page) ? screens[page]()
    : info ? layout(`${heading(info[0], '')}${info[1]}`) : startPage();

  const pageHeading = main.querySelector('h1');
  const title = pageHeading?.querySelector('.heading-secondary')?.nextSibling?.textContent.trim()
    || pageHeading?.querySelector('label')?.textContent.trim()
    || pageHeading?.textContent.trim() || 'Petitions';
  document.title = title + ' | Petitions research prototype';
  document.querySelectorAll('[data-nav]').forEach(link => {
    const active = link.dataset.nav === page;
    link.parentElement.toggleAttribute('data-active', active);
    if (active) {
      link.setAttribute('aria-current', 'page');
      link.parentElement.setAttribute('aria-current', 'true');
    } else {
      link.removeAttribute('aria-current');
      link.parentElement.removeAttribute('aria-current');
    }
  });
  if (moveFocus) {
    menu.setAttribute('aria-expanded', 'false');
    pageHeading?.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }
}

function advance(next, editing = false) {
  session.furthest = Math.max(session.furthest, creationSteps.indexOf(next));
  save();
  go(next + (editing ? '?edit=1' : ''));
}

function showErrors(form, errors) {
  form.querySelector('.error-overview')?.remove();
  form.querySelectorAll('.error-message').forEach(message => message.remove());
  form.querySelectorAll('[aria-invalid]').forEach(input => {
    input.removeAttribute('aria-invalid');
    input.setAttribute('aria-describedby', input.getAttribute('aria-describedby')?.replace(/ ?[\w-]+-error/g, '') || '');
  });
  const summary = document.createElement('div');
  summary.className = 'error-overview';
  summary.tabIndex = -1;
  summary.setAttribute('role', 'alert');
  summary.innerHTML = '<h2 class="heading-3">There’s a problem</h2><ul>' + errors.map(([id, message]) =>
    `<li><a href="#${id}" data-error-target="${id}">${message}</a></li>`).join('') + '</ul>';
  form.prepend(summary);
  errors.forEach(([id, message]) => {
    const input = document.getElementById(id);
    input.setAttribute('aria-invalid', 'true');
    input.setAttribute('aria-describedby', [input.getAttribute('aria-describedby'), id + '-error'].filter(Boolean).join(' '));
    const feedback = document.createElement('p');
    feedback.className = 'error-message';
    feedback.id = id + '-error';
    feedback.textContent = message;
    (input.type === 'radio' ? input.parentElement : input).before(feedback);
  });
  summary.focus();
}

const validEmail = value => /^[^\s@]+@[^\s@]+\.[^\s@]+$/u.test(value);
const validPostcode = value => /^(?:GIR0AA|[A-Z]{1,2}\d[A-Z\d]?\d[A-Z]{2})$/u.test(value);

function getContact(form, data) {
  const postcode = String(data.get('postcode')).toUpperCase().replace(/\s+/g, '');
  const contact = {
    name: data.get('name').trim(),
    email: data.get('email').trim(),
    emailAgain: data.get('emailAgain').trim(),
    location: data.get('location'),
    postcode: data.get('location') === 'GB' ? postcode.replace(/(.{3})$/, ' $1').trim() : '',
    updates: data.has('updates'),
  };
  const errors = [];
  if (!contact.name) errors.push(['name', 'Enter a full name.']);
  if (!validEmail(contact.email)) errors.push(['email', 'Enter a valid email address.']);
  if (!contact.emailAgain || contact.emailAgain.toLowerCase() !== contact.email.toLowerCase()) {
    errors.push(['emailAgain', 'Enter the same email address again.']);
  }
  if (contact.location === 'GB' && !validPostcode(postcode)) {
    errors.push(['postcode', 'Enter a UK postcode such as SW1A 1AA.']);
  }
  if (errors.length) {
    showErrors(form, errors);
    return null;
  }
  return contact;
}

function fillContactSample(values) {
  const form = main.querySelector('form');
  for (const [key, value] of Object.entries(values)) {
    const field = form.elements.namedItem(key);
    if (field.type === 'checkbox') field.checked = value;
    else field.value = value;
  }
  form.elements.location.dispatchEvent(new Event('input', { bubbles: true }));
  form.elements.namedItem('name').focus();
}

function finishSupporters() {
  session.supporters = 5;
  session.phase = 'moderation';
  save();
  go('moderation');
}

function beginSupport() {
  delete session.supportEligibility;
  delete session.supportDraft;
  delete session.pendingSupport;
  save();
  go('support-sign');
}

document.addEventListener('submit', event => {
  const form = event.target;
  const task = form.dataset.form;
  if (!task) return;
  event.preventDefault();
  const data = new FormData(form);
  const editing = form.dataset.editing === 'true';
  if (task === 'search') {
    const query = data.get('query').trim();
    go(query ? 'browse?' + new URLSearchParams({ query }) : 'browse');
  } else if (task === 'eligibility' || task === 'supportEligibility') {
    const answer = data.get(task);
    if (!answer) return showErrors(form, [[task + '-yes', 'Select Yes or No.']]);
    if (task === 'supportEligibility') {
      session.supportEligibility = answer;
      save();
      go(answer === 'yes' ? 'support-contact' : 'support-ineligible');
    } else {
      session.draft.eligibility = answer;
      if (answer === 'yes') advance('title');
      else {
        session.furthest = 0;
        save();
        go('ineligible');
      }
    }
  } else if (Object.hasOwn(textFields, task)) {
    const { required, limit } = textFields[task];
    const value = data.get(task).trim();
    if (required && !value) return showErrors(form, [[task, 'Enter ' + (task === 'title' ? 'a petition title.' : 'what you want to happen.')]]);
    if ([...value].length > limit) return showErrors(form, [[task, 'Use ' + limit + ' characters or fewer.']]);
    if (/^[-=+@]/u.test(value)) return showErrors(form, [[task, 'Start with a word, such as an action you want to see.']]);
    session.draft[task] = value;
    if (task === 'title') advance('similar', editing);
    else advance(editing ? 'review' : task === 'summary' ? 'details' : 'creator');
  } else if (task === 'creator' || task === 'support-contact') {
    const contact = getContact(form, data);
    if (!contact) return;
    if (task === 'creator') {
      Object.assign(session.draft, contact);
      advance('review');
    } else {
      const email = contact.email.toLowerCase();
      if (email === session.draft.email.toLowerCase() || session.supportEmails?.includes(email)) {
        return showErrors(form, [['email', 'Enter a different sample email address for this supporter.']]);
      }
      session.supportDraft = contact;
      save();
      go('support-review');
    }
  } else if (task === 'review') {
    session.phase = 'submitted';
    save();
    go('submitted');
  } else if (task === 'support-review') {
    session.pendingSupport = true;
    save();
    go('support-confirm');
  }
});

main.addEventListener('input', event => {
  const input = event.target;
  if (input.dataset.limit) {
    const limit = Number(input.dataset.limit);
    const count = document.querySelector('#character-count');
    count.textContent = countLabel(input.value, limit);
    count.classList.toggle('over-limit', [...input.value.trim()].length > limit);
  }
  if (input.id === 'location') {
    document.querySelector('#postcode-row').hidden = input.value !== 'GB';
  }
});

main.addEventListener('click', event => {
  const error = event.target.closest('[data-error-target]');
  if (error) {
    event.preventDefault();
    document.getElementById(error.dataset.errorTarget)?.focus();
    return;
  }
  const control = event.target.closest('[data-action]');
  if (!control) return;
  switch (control.dataset.action) {
    case 'continue-after-similar':
      advance('summary');
      break;
    case 'back-to-review':
      go('review');
      break;
    case 'get-advice':
      requestAdvice();
      break;
    case 'example':
      session = freshSession();
      session.draft = { ...example };
      advance('eligibility');
      break;
    case 'reset':
      session = freshSession();
      save();
      go('start');
      break;
    case 'sample-creator': {
      const { name, email, emailAgain, location, postcode, updates } = example;
      fillContactSample({ name, email, emailAgain, location, postcode, updates });
      break;
    }
    case 'sample-supporter': {
      const number = session.supporters + 1;
      const email = 'supporter' + number + '@example.test';
      fillContactSample({ name: 'Sample Supporter ' + number, email, emailAgain: email, location: 'GB', postcode: 'SW1A 1AA' });
      break;
    }
    case 'open-support':
      session.phase = 'gathering';
      save();
      go('supporters');
      break;
    case 'start-support':
      beginSupport();
      break;
    case 'simulate-support':
      finishSupporters();
      break;
    case 'confirm-support':
      if (!session.pendingSupport) break;
      session.supportEmails = [...(session.supportEmails || []), session.supportDraft.email.toLowerCase()];
      delete session.pendingSupport;
      delete session.supportDraft;
      delete session.supportEligibility;
      session.supporters += 1;
      if (session.supporters >= 5) finishSupporters();
      else {
        save();
        go('supporters');
      }
      break;
    case 'publish':
      session.phase = 'published';
      session.publishedAt = new Date().toISOString();
      save();
      go('published');
      break;
    case 'reject':
      session.phase = 'rejected';
      save();
      go('rejected');
      break;
    case 'public-sign':
      session.publicSigned = true;
      save();
      render(false);
      document.querySelector('.prototype-status').focus();
      break;
  }
});

document.querySelector('#skip-link').addEventListener('click', event => {
  event.preventDefault();
  main.focus();
  main.scrollIntoView({ block: 'start' });
});

menu.addEventListener('click', () => {
  menu.setAttribute('aria-expanded', String(menu.getAttribute('aria-expanded') !== 'true'));
});
window.addEventListener('hashchange', () => render());
render(false);
