import { createAuthClient } from "@neon/auth";
const base = process.env.NEON_AUTH_BASE_URL;
if(!base){ console.error("Set NEON_AUTH_BASE_URL (see .env.local)"); process.exit(1); }
const client = createAuthClient(base);
const email = `studymate-test-${Date.now()}@example.com`;
const password = "TestPass123!";
const up = await client.signUp.email({email, password, name:"StudyMate Test", callbackURL:"https://studymate-vc79.onrender.com/"}, {headers:{Origin:"https://studymate-vc79.onrender.com"}});
console.log("signUp error:", up.error ? JSON.stringify(up.error).slice(0,300) : null);
console.log("signUp user:", up.data?.user ? {id: up.data.user.id, email: up.data.user.email, name: up.data.user.name} : null);
const sess = await client.getSession();
console.log("getSession error:", sess.error ? JSON.stringify(sess.error).slice(0,300) : null);
console.log("session user:", sess.data?.user ? {id: sess.data.user.id, email: sess.data.user.email} : null);
const inn = await client.signIn.email({email, password}, {headers:{Origin:"https://studymate-vc79.onrender.com"}});
console.log("signIn error:", inn.error ? JSON.stringify(inn.error).slice(0,300) : null);
console.log("signIn user:", inn.data?.user ? {id: inn.data.user.id, email: inn.data.user.email} : null);
const sess2 = await client.getSession();
console.log("session after signIn:", sess2.data?.user ? {id: sess2.data.user.id, email: sess2.data.user.email} : null);
