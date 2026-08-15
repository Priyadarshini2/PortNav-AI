/* ============================================================
   static/js/login.js
   ============================================================
   Handles normal user login on the public APACS portal.
   ============================================================ */

async function handleLoginSubmit(event) {

    event.preventDefault();

    const username =
        document.getElementById("loginUsername").value.trim();

    const password =
        document.getElementById("loginPassword").value;

    const errorBox =
        document.getElementById("loginErrorMsg");

    const submitBtn =
        document.getElementById("loginSubmitBtn");


    // Hide previous error
    errorBox.style.display = "none";
    errorBox.innerHTML = "";


    // Disable button while login is processing
    submitBtn.disabled = true;
    submitBtn.innerText = "Signing In...";


    try {

        const response = await fetch("/login", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                username: username,
                password: password
            })
        });


        const data = await response.json();


        if (data.success) {

            // Normal user goes to normal dashboard
            window.location.href = "/";

        } else {

            errorBox.innerHTML =
                data.message || "Invalid username or password.";

            errorBox.style.display = "block";
        }


    } catch (err) {

        errorBox.innerHTML =
            "Unable to connect to the server.";

        errorBox.style.display = "block";

    }


    submitBtn.disabled = false;
    submitBtn.innerText = "Secure Sign In";
}