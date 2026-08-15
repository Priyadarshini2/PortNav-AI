// ==========================================================
// PortGENIE Chatbot JavaScript
// ==========================================================

// ---------- DOM Elements ----------

const chatScroller = document.getElementById("chat-scroller");
const msgInjectionPoint = document.getElementById("async-msg-injection-point");
const typingIndicator = document.getElementById("typing-indicator-row");
const inputField = document.getElementById("user-query-input");

let selectedLanguage = "english";

// Avatar URL passed from chatbot.html
const avatarUrl =
    (window.PORTGENIE_CONFIG &&
     window.PORTGENIE_CONFIG.avatarUrl)
     ? window.PORTGENIE_CONFIG.avatarUrl
     : "";


// ==========================================================
// Language Selection
// ==========================================================

document.getElementById("englishBtn").addEventListener("click", function () {

    selectedLanguage = "english";

    this.classList.add("active");
    document.getElementById("hindiBtn").classList.remove("active");

});

document.getElementById("hindiBtn").addEventListener("click", function () {

    selectedLanguage = "hindi";

    this.classList.add("active");
    document.getElementById("englishBtn").classList.remove("active");

});


// ==========================================================
// Open / Close Chat Window
// ==========================================================

function toggleChatWindow(show) {

    document.getElementById("chat-container-window").style.display =
        show ? "block" : "none";

    document.getElementById("portgenie-launcher-fab").style.display =
        show ? "none" : "flex";

    if (show) {
        scrollToBottom();
        inputField.focus();
    }

}


// ==========================================================
// Enter Key
// ==========================================================

function handleKeyPress(event) {

    if (event.key === "Enter") {
        submitUserQuery();
    }

}


// ==========================================================
// Auto Scroll
// ==========================================================

function scrollToBottom() {

    chatScroller.scrollTop = chatScroller.scrollHeight;

}


// ==========================================================
// Quick Reply
// ==========================================================

function sendQuickReply(text) {

    inputField.value = text;
    submitUserQuery();

}


// ==========================================================
// Submit User Query
// ==========================================================

function submitUserQuery() {

    const queryText = inputField.value.trim();

    if (!queryText)
        return;

    inputField.value = "";
    inputField.focus();	

    const currentTime = new Date().toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit"
    });


    // ---------------- User Bubble ----------------

    const userHtml = `
        <div class="disha-row user-variant">

            <div class="disha-bubble-wrapper">

                <div class="disha-bubble">
                    ${escapeHtml(queryText)}
                </div>

                <div class="disha-time">
                    ${currentTime}
                </div>

            </div>

        </div>
    `;

    msgInjectionPoint.insertAdjacentHTML("beforeend", userHtml);


    // ---------------- Typing ----------------

    typingIndicator.style.display = "flex";
    scrollToBottom();


    // ---------------- Backend Call ----------------

    fetch("/ask", {

        method: "POST",

        headers: {
            "Content-Type": "application/json"
        },

        body: JSON.stringify({

            message: queryText,
            language: selectedLanguage

        })

    })

    .then(response => {
    if (!response.ok) {
        throw new Error("Server returned " + response.status);
    }
    return response.json();
})

    .then(data => {

        typingIndicator.style.display = "none";


        // ---------------- Bot Bubble ----------------

const rawResponse =
    data.response || "Sorry, I couldn't understand your request.";

const redirectMatch =
    rawResponse.match(/<!--REDIRECT:(.*?)-->/);

const botResponse =
    rawResponse.replace(/<!--REDIRECT:.*?-->/g, "").trim()
        // The backend/LLM separates numbered steps and paragraphs with
        // plain "\n" newlines, but this response is inserted via
        // innerHTML below -- and HTML collapses plain newlines by
        // default, silently flattening any numbered list (e.g. "1. ...
        // 2. ... 3. ...") into one unbroken paragraph. Converting each
        // newline into a real <br> tag here makes that formatting
        // actually visible in the chat bubble.
        .replace(/\n/g, "<br>");

const botHtml = `

<div class="disha-row">

    <img
        class="disha-body-avatar"
        src="${avatarUrl}"
        alt="PortGENIE">

    <div class="disha-bubble-wrapper">

        <div class="disha-bubble">

            ${botResponse}

        </div>

        <div class="disha-time">

            ${data.timestamp || currentTime}

        </div>

    </div>

</div>
`;

        msgInjectionPoint.insertAdjacentHTML(
            "beforeend",
            botHtml
        );

        scrollToBottom();


        // ---------------- Redirect ----------------

        if (redirectMatch && redirectMatch[1]) {

            const redirectUrl = redirectMatch[1];

            setTimeout(function () {

                window.location.href = redirectUrl;

            }, 1200);

        }

    })

    .catch(error => {

        typingIndicator.style.display = "none";

        console.error("PortGENIE Error:", error);

        const errorHtml = `

        <div class="disha-row">

            <img
                class="disha-body-avatar"
                src="${avatarUrl}"
                alt="PortGENIE">

            <div class="disha-bubble-wrapper">

                <div class="disha-bubble">

                    Sorry, I couldn't process your request.
                    Please try again.

                </div>

            </div>

        </div>
        `;

        msgInjectionPoint.insertAdjacentHTML(
            "beforeend",
            errorHtml
        );

        scrollToBottom();

    });

}


// ==========================================================
// Clear Chat
// ==========================================================

function clearChatHistory() {

    fetch("/clear_chat", {

        method: "POST"

    })

    .then(() => {

        msgInjectionPoint.innerHTML = "";

        toggleChatWindow(false);

    });

}


// ==========================================================
// Escape HTML
// ==========================================================

function escapeHtml(text) {

    return text

        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");

}