package dev.ivabus.monlearner

import android.app.Application
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.core.storage.DataStoreAppPreferences

class MonLearnerApplication : Application() {
    lateinit var appState: AppState
        private set

    override fun onCreate() {
        super.onCreate()
        val prefs = DataStoreAppPreferences(this)
        appState = AppState(preferences = prefs, appContext = this)
    }
}
