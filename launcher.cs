// Flux Studio launcher — double-clickable entry point.
// Joins the studio website if the server is already up, otherwise starts it
// (hidden, via pythonw) and waits for the port before opening the browser.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net.Sockets;
using System.Threading;
using System.Windows.Forms;

static class FluxStudioLauncher
{
    const int StudioPort = 8777;
    const string Url = "http://127.0.0.1:8777";

    [STAThread]
    static void Main()
    {
        Application.EnableVisualStyles();
        string dir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
        string serverPy = Path.Combine(dir, "server.py");

        Form f = new Form();
        f.Text = "Flux Studio";
        f.FormBorderStyle = FormBorderStyle.FixedDialog;
        f.StartPosition = FormStartPosition.CenterScreen;
        f.ClientSize = new Size(380, 96);
        f.MaximizeBox = false;
        f.MinimizeBox = false;
        Label lbl = new Label();
        lbl.Left = 20; lbl.Top = 18; lbl.Width = 340; lbl.Height = 56;
        lbl.Font = new Font("Segoe UI", 10F);
        lbl.Text = "Looking for the Flux Studio server…";
        f.Controls.Add(lbl);
        f.Show();
        Application.DoEvents();

        try
        {
            if (!PortOpen(400))
            {
                if (!File.Exists(serverPy))
                {
                    Fail(f, lbl, "server.py is missing next to Flux Studio.exe.");
                    return;
                }
                List<string> pythons = new List<string>();
                string venv = @"C:\Users\louis\ComfyUI\venv\Scripts\pythonw.exe";
                string sys = @"C:\Users\louis\AppData\Local\Programs\Python\Python312\pythonw.exe";
                if (File.Exists(venv)) pythons.Add(venv);
                if (File.Exists(sys)) pythons.Add(sys);
                pythons.Add("pythonw.exe");   // last resort: PATH

                bool launched = false;
                foreach (string py in pythons)
                {
                    try
                    {
                        ProcessStartInfo psi = new ProcessStartInfo(py, "\"" + serverPy + "\"");
                        psi.WorkingDirectory = dir;
                        psi.UseShellExecute = false;
                        psi.CreateNoWindow = true;
                        Process.Start(psi);
                        launched = true;
                        break;
                    }
                    catch { /* try next candidate */ }
                }
                if (!launched)
                {
                    Fail(f, lbl, "No Python (pythonw) found — cannot start the server.");
                    return;
                }
                lbl.Text = "Starting the server — first launch can take a moment…";
                Application.DoEvents();
                if (!WaitPort(30000))
                {
                    Fail(f, lbl, "The server did not come up in 30 seconds. Run start.bat to see why.");
                    return;
                }
            }
            lbl.Text = "Opening Flux Studio in your browser…";
            Application.DoEvents();
            try { Process.Start(new ProcessStartInfo(Url) { UseShellExecute = true }); }
            catch { /* browser association problem — server is still up */ }
            Thread.Sleep(500);
        }
        finally
        {
            f.Close();
        }
    }

    static void Fail(Form f, Label lbl, string msg)
    {
        lbl.Text = msg;
        Application.DoEvents();
        MessageBox.Show(f, msg, "Flux Studio", MessageBoxButtons.OK, MessageBoxIcon.Warning);
    }

    static bool PortOpen(int timeoutMs)
    {
        try
        {
            using (TcpClient c = new TcpClient())
            {
                IAsyncResult ar = c.BeginConnect("127.0.0.1", StudioPort, null, null);
                bool ok = ar.AsyncWaitHandle.WaitOne(timeoutMs);
                if (ok) c.EndConnect(ar);
                return ok && c.Connected;
            }
        }
        catch { return false; }
    }

    static bool WaitPort(int timeoutMs)
    {
        int waited = 0;
        while (waited < timeoutMs)
        {
            if (PortOpen(400)) return true;
            Thread.Sleep(500);
            waited += 500;
        }
        return PortOpen(400);
    }
}